import os
import sys

import numpy as np
import torch
torch.set_num_threads(1)
import scipy
import multiprocessing

from bingo.evaluation.fitness_function import VectorBasedFunction
from bingo.evolutionary_algorithms.age_fitness import AgeFitnessEA
from bingo.evaluation.evaluation import Evaluation
from bingo.evolutionary_optimizers.island import Island
from bingo.stats.pareto_front import ParetoFront
from bingo.local_optimizers.continuous_local_opt_md import ContinuousLocalOptimizationMD
from bingo.symbolic_regression.agraphMD.component_generator_md import ComponentGeneratorMD
from bingo.symbolic_regression.agraphMD.crossover_md import AGraphCrossoverMD
from bingo.symbolic_regression.agraphMD.generator_md import AGraphGeneratorMD
from bingo.symbolic_regression.agraphMD.mutation_md import AGraphMutationMD
from bingo.symbolic_regression.explicit_regression_md import ExplicitRegressionMD, ExplicitTrainingDataMD

CPU_COUNT = multiprocessing.cpu_count()
POP_SIZE = 300
STACK_SIZE = 20

sqrt2 = np.sqrt(2)
sqrt3 = np.sqrt(3)

# Rotation from Voigt basis to the Natural basis
d_trans = 1.0/np.sqrt(6) * np.array([[ sqrt2, sqrt2, sqrt2, 0,       0,       0      ],
                                      [ -1,    -1,    2,     0,       0,       0      ],
                                      [-sqrt3,  sqrt3, 0,    0,       0,       0      ],
                                      [ 0,      0,    0,     2*sqrt3, 0,       0      ],
                                      [ 0,      0,    0,     0,       2*sqrt3, 0      ],
                                      [ 0,      0,    0,     0,       0,       2*sqrt3]])


class ParentAgraphIndv:
    """
    Wraps a mapping individual P(alpha) to form the quadratic yield function:

        f(sigma, alpha) = sigma.T @ P(alpha) @ sigma

    where sigma are the deviatoric principal stresses and alpha is the
    equivalent plastic strain.
    """
    def __init__(self, mapping_indv):
        self.mapping_indv = mapping_indv

    def evaluate_equation_at(self, x, detach=True):
        principal_stresses, state_parameters = x
        P_mapped = self.mapping_indv.evaluate_equation_at_no_detach([state_parameters])
        yield_stresses = torch.transpose(principal_stresses, 1, 2) @ P_mapped @ principal_stresses

        if detach:
            return yield_stresses.detach().numpy()
        return yield_stresses

    def evaluate_equation_with_x_gradient_at(self, x):
        for inp in x:
            inp.grad = None
            inp.requires_grad = True

        yield_stresses = self.evaluate_equation_at(x, detach=False)

        if yield_stresses.requires_grad:
            yield_stresses.sum().backward()

        full_derivative = []
        for inp in x:
            grad = inp.grad
            if grad is None:
                try:
                    grad = torch.zeros((yield_stresses.shape[0], inp.shape[1]))
                except IndexError:
                    grad = torch.zeros((yield_stresses.shape[0]))
            full_derivative.append(grad.detach().numpy())

        for inp in x:
            inp.requires_grad = False

        return yield_stresses.detach().numpy(), full_derivative


class ParentFitnessToChildFitness(VectorBasedFunction):
    """
    Adapts a fitness function defined over ParentAgraphIndv to accept a raw
    mapping individual (child). The child is wrapped into a ParentAgraphIndv
    before evaluation. Also enforces positive-definiteness of P(alpha) by
    penalizing individuals whose mapped matrices fail a Cholesky check at a
    dense grid of alpha values.
    """
    def __init__(self, *, fitness_for_parent):
        super().__init__(metric="mse")
        self.fitness_fn = fitness_for_parent

    def evaluate_fitness_vector(self, individual):
        parent_agraph = ParentAgraphIndv(individual)
        fitness = self.fitness_fn.evaluate_fitness_vector(parent_agraph)

        eqps_max = np.amax(self.fitness_fn.training_data.x[1].detach().numpy())
        n_points = len(self.fitness_fn.training_data.x[1])
        x_gran = np.linspace(0, eqps_max, n_points)

        # Check positive-definiteness over a dense grid of alpha values
        P_mapped_dev = individual.evaluate_equation_at(np.array([x_gran]))
        P_template = np.zeros((6, 6))
        for P_candidate_dev in P_mapped_dev:
            P_template[1:, 1:] = P_candidate_dev
            P_candidate = d_trans.T @ P_template @ d_trans
            _, info = scipy.linalg.lapack.dpotrf(P_candidate + np.eye(P_candidate.shape[1]) * 1e-16)
            if info != 0:
                fitness *= 1e16
                return fitness

        return fitness


def remove_hydrostatic_dependence(data):
    """
    Rotates Voigt stress vectors into the Natural basis and drops the
    hydrostatic component, returning an (N, 6) array whose first five columns
    are deviatoric stress coordinates and the last column is the original state
    parameter.
    """
    stress_vectors = (d_trans @ data[:, :6].T).T
    # Yield surface is assumed independent of hydrostatic stress, so only the
    # 5D deviatoric subspace is retained (index 1:6).
    return np.column_stack([stress_vectors[:, 1:6], data[:, 6]])


def remove_nan_separators(data):
    """Removes NaN-row separators between yield surface trajectories."""
    return data[~np.any(np.isnan(data), axis=1)]


def run_deviatoric_experiment(dataset_path,
                              processors,
                              max_generations=100,
                              checkpoint_path="checkpoints"):
    """
    Runs a bingo symbolic regression search for the mapping matrix P(alpha)
    on the given dataset.

    Args:
        dataset_path:    Path to the training data file (whitespace- or
                         comma-delimited). Columns: 6 Voigt stress components
                         followed by 1 state parameter (equiv. plastic strain).
                         Yield surface trajectories may be separated by NaN rows.
        processors:      Number of parallel worker processes.
        max_generations: Maximum number of evolutionary generations.
        checkpoint_path: Directory for bingo checkpoint files.
    """
    delimiter = None
    data_pre = np.loadtxt(dataset_path, delimiter=delimiter)
    print("running w/ dataset:", dataset_path)

    data = remove_hydrostatic_dependence(data_pre)
    data = remove_nan_separators(data)

    state_param_dims = [(1, 1)]
    output_dim = (5, 5)

    x_0 = torch.from_numpy(data[:, :5].reshape((-1, 5, 1))).double()
    x_1 = torch.from_numpy(data[:, 5].reshape((-1, 1, 1))).double()
    x = [x_0, x_1]

    # Target: yield stress is constant (= 1) across all points on a given surface
    y = np.ones((x_0.size(0), 1, 1))
    explicit_training_data = ExplicitTrainingDataMD(x, y)
    explicit_fitness = ExplicitRegressionMD(explicit_training_data)

    parent_explicit = ParentFitnessToChildFitness(fitness_for_parent=explicit_fitness)

    local_opt_fitness = ContinuousLocalOptimizationMD(parent_explicit, algorithm="lm", param_init_bounds=[-1, 1])

    print(f"using {processors}/{CPU_COUNT} cpus")
    evaluator = Evaluation(local_opt_fitness, multiprocess=processors)

    component_generator = ComponentGeneratorMD(state_param_dims, possible_dims=[(5, 5), (1, 1)])
    component_generator.add_operator("+")
    component_generator.add_operator("*")
    component_generator.add_operator("/")

    crossover = AGraphCrossoverMD()
    mutation = AGraphMutationMD(component_generator)
    agraph_generator = AGraphGeneratorMD(STACK_SIZE, component_generator, state_param_dims, output_dim,
                                         use_simplification=False, use_pytorch=True, use_symmetric_constants=True)

    ea = AgeFitnessEA(evaluator, agraph_generator, crossover, mutation, 0.3, 0.6, POP_SIZE)

    pareto_front = ParetoFront(
        secondary_key=lambda ag: ag.get_complexity(),
        similarity_function=lambda ag_1, ag_2: (
            ag_1.fitness == ag_2.fitness and ag_1.get_complexity() == ag_2.get_complexity()
        ))

    island = Island(ea, agraph_generator, POP_SIZE, hall_of_fame=pareto_front)

    island.evolve(1)
    island.evolve_until_convergence(max_generations=max_generations,
                                    fitness_threshold=1e-5,
                                    convergence_check_frequency=10,
                                    num_checkpoints=None,
                                    checkpoint_base_name=f"{checkpoint_path}/checkpoint")

    print("Finished bingo run, pareto front is:")
    print(pareto_front)
    print('best individual=', island.get_best_individual())

    with open('output.txt', 'w') as f:
        print(pareto_front, file=f)


if __name__ == '__main__':
    """
    Discovers P_ten(alpha), a strongly-typed symbolic regression (SR) mapping
    that returns a 5x5 positive-definite matrix representing the deviatoric
    quadratic term of the yield function, parameterized by the equivalent
    plastic strain alpha. Positive-definiteness is enforced during evolution
    via a Cholesky penalty.

    Usage:
        python P_SR_Discovery.py <processors> <dataset>

    Arguments:
        processors  Number of parallel worker processes for bingo evaluation.
        dataset     Dataset to run. One of: fcc, hcp, hill.

    Example:
        python P_SR_Discovery.py 8 fcc

    Outputs:
        checkpoints/<dataset>/   Bingo checkpoint files saved during evolution.
        output.txt               Pareto front and best individual from the final run.
    """
    processors = int(sys.argv[1])
    dataset = sys.argv[2]

    SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
    TRAINING_DATA_DIR = os.path.join(SCRIPT_DIR, '..', 'training_data')

    dataset_configs = {
        'fcc': {
            'data_path': os.path.join(TRAINING_DATA_DIR, 'VPSC_FCC_BINGO.txt'),
            'checkpoint_path': os.path.join('checkpoints', 'fcc'),
        },
        'hcp': {
            'data_path': os.path.join(TRAINING_DATA_DIR, 'VPSC_HCP_BINGO.txt'),
            'checkpoint_path': os.path.join('checkpoints', 'hcp'),
        },
        'hill': {
            'data_path': os.path.join(TRAINING_DATA_DIR, 'hill48_bingo.csv'),
            'checkpoint_path': os.path.join('checkpoints', 'hill'),
        },
    }

    if dataset not in dataset_configs:
        raise ValueError(f"Unknown dataset '{dataset}'. Choose from: {list(dataset_configs)}")

    config = dataset_configs[dataset]
    if not os.path.exists(config['checkpoint_path']):
        os.makedirs(config['checkpoint_path'])
    run_deviatoric_experiment(
        config['data_path'],
        processors=processors,
        max_generations=5000,
        checkpoint_path=config['checkpoint_path'],
    )
