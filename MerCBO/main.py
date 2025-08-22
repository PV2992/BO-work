# -*- coding: utf-8 -*-
import sys
import time
import argparse

import torch
import numpy as np  # kept for consistency with existing code paths

from MerCBO.graphGP.kernels.diffusionkernel import DiffusionKernel
from MerCBO.graphGP.models.gp_regression import GPRegression
from MerCBO.graphGP.sampler.sample_posterior import posterior_sampling

from MerCBO.acquisition.acquisition_optimization import (
    next_evaluation,
    next_evaluation_with_thompson_sampling,
)
from MerCBO.acquisition.acquisition_functions import expected_improvement
from MerCBO.acquisition.acquisition_marginalization import inference_sampling

from MerCBO.utils import model_data_filenames, load_model_data, displaying_and_logging

from MerCBO.experiments.random_seed_config import generate_random_seed_pair_ising
from MerCBO.experiments.test_functions.binary_categorical import Ising
from MerCBO.experiments.test_functions.labs import LABS_OBJ

# NEW: Transformer-encoder BO objective
from MerCBO.experiments.test_functions.encoder_bo import EncoderBO

EXPERIMENTS_DIRECTORY = '../MerCBO_experiments'


def MerCBO(objective=None, n_eval=200, path=None, parallel=False, store_data=True, **kwargs):
    """
    Main MerCBO loop.

    :param objective: an instantiated objective with attributes:
                      - n_vertices, adjacency_mat, fourier_freq, fourier_basis, suggested_init
                      - evaluate(x) -> Tensor([score])
    :param n_eval: number of acquisition steps
    :param path:   path to a saved model/data (mutually exclusive with objective)
    :param parallel: unused (kept for API compatibility)
    :param store_data: whether to persist logs/snapshots
    """
    assert (path is None) != (objective is None)
    acquisition_func = expected_improvement

    n_vertices = adj_mat_list = None
    eval_inputs = eval_outputs = log_beta = sorted_partition = None
    time_list = elapse_list = pred_mean_list = pred_std_list = pred_var_list = None

    if objective is not None:
        exp_dir = EXPERIMENTS_DIRECTORY
        objective_id_list = [objective.__class__.__name__]
        if hasattr(objective, 'random_seed_info'):
            objective_id_list.append(objective.random_seed_info)
        if hasattr(objective, 'lamda'):
            objective_id_list.append('%.1E' % objective.lamda)
        if hasattr(objective, 'data_type'):
            objective_id_list.append(objective.data_type)
        objective_id_list.append('MerCBO')
        objective_name = '_'.join(objective_id_list)
        model_filename, data_cfg_filaname, logfile_dir = model_data_filenames(
            exp_dir=exp_dir, objective_name=objective_name
        )

        n_vertices = objective.n_vertices
        adj_mat_list = objective.adjacency_mat
        grouped_log_beta = torch.ones(len(objective.fourier_freq))
        fourier_freq_list = objective.fourier_freq
        fourier_basis_list = objective.fourier_basis

        # Warm-up evals
        suggested_init = objective.suggested_init  # 2D LongTensor
        n_init = suggested_init.size(0)

        kernel = DiffusionKernel(
            grouped_log_beta=grouped_log_beta,
            fourier_freq_list=fourier_freq_list,
            fourier_basis_list=fourier_basis_list,
        )
        surrogate_model = GPRegression(kernel=kernel)

        eval_inputs = suggested_init
        eval_outputs = torch.zeros(eval_inputs.size(0), 1, device=eval_inputs.device)
        for i in range(eval_inputs.size(0)):
            eval_outputs[i] = objective.evaluate(eval_inputs[i])
        assert not torch.isnan(eval_outputs).any()

        log_beta = eval_outputs.new_zeros(eval_inputs.size(1))
        sorted_partition = [[m] for m in range(eval_inputs.size(1))]

        time_list = [time.time()] * n_init
        elapse_list = [0] * n_init
        pred_mean_list = [0] * n_init
        pred_std_list = [0] * n_init
        pred_var_list = [0] * n_init

        surrogate_model.init_param(eval_outputs)
        print('(%s) Burn-in' % time.strftime('%H:%M:%S', time.localtime()))
        sample_posterior = posterior_sampling(
            surrogate_model, eval_inputs, eval_outputs, n_vertices, adj_mat_list,
            log_beta, sorted_partition, n_sample=1, n_burn=99, n_thin=1
        )
        log_beta = sample_posterior[1][0]
        sorted_partition = sample_posterior[2][0]
        print('')
    else:
        surrogate_model, cfg_data, logfile_dir = load_model_data(path, exp_dir=EXPERIMENTS_DIRECTORY)

    for _ in range(n_eval):
        start_time = time.time()
        reference = torch.min(eval_outputs, dim=0)[0].item()
        print('(%s) Sampling' % time.strftime('%H:%M:%S', time.localtime()))
        sample_posterior = posterior_sampling(
            surrogate_model, eval_inputs, eval_outputs, n_vertices, adj_mat_list,
            log_beta, sorted_partition, n_sample=10, n_burn=0, n_thin=1
        )
        hyper_samples, log_beta_samples, partition_samples, freq_samples, basis_samples, edge_mat_samples = sample_posterior
        log_beta = log_beta_samples[-1]
        sorted_partition = partition_samples[-1]
        print('')

        x_opt = eval_inputs[torch.argmin(eval_outputs)]
        inference_samples = inference_sampling(
            eval_inputs, eval_outputs, n_vertices,
            hyper_samples, log_beta_samples, partition_samples,
            freq_samples, basis_samples
        )

        # ------ acquisition function optimization (Thompson sampling) ------
        suggestion = next_evaluation_with_thompson_sampling(
            eval_inputs, eval_outputs, inference_samples, partition_samples,
            hyper_samples[-1][-1], n_vertices, log_beta
        )
        next_eval, pred_mean, pred_std, pred_var = suggestion
        # -------------------------------------------------------------------

        processing_time = time.time() - start_time

        eval_inputs = torch.cat([eval_inputs, next_eval.view(1, -1)], 0)
        eval_outputs = torch.cat([eval_outputs, objective.evaluate(eval_inputs[-1]).view(1, 1)])
        assert not torch.isnan(eval_outputs).any()

        time_list.append(time.time())
        elapse_list.append(processing_time)
        pred_mean_list.append(pred_mean.item())
        pred_std_list.append(pred_std.item())
        pred_var_list.append(pred_var.item())

        displaying_and_logging(
            logfile_dir, eval_inputs, eval_outputs, pred_mean_list, pred_std_list, pred_var_list,
            time_list, elapse_list, hyper_samples, log_beta_samples, store_data
        )
        print('Optimizing %s with regularization %.2E up to %4d visualization random seed : %s'
              % (objective.__class__.__name__,
                 objective.lamda if hasattr(objective, 'lamda') else 0,
                 n_eval,
                 objective.random_seed_info if hasattr(objective, 'random_seed_info') else 'none'))


if __name__ == '__main__':
    parser_ = argparse.ArgumentParser(
        description='MerCBO : Mercer Features for Efficient Combinatorial Bayesian Optimization'
    )
    parser_.add_argument('--n_eval', dest='n_eval', type=int, default=1)
    parser_.add_argument('--path', dest='path')
    parser_.add_argument('--objective', dest='objective',
                         help="One of: 'ising', 'labs', 'encoder' (Transformer dense-connection BO)")
    parser_.add_argument('--lamda', dest='lamda', type=float, default=None)
    parser_.add_argument('--random_seed_config', dest='random_seed_config', type=int, default=None)
    parser_.add_argument('--parallel', dest='parallel', action='store_true', default=False)
    parser_.add_argument('--device', dest='device', type=int, default=None)

    args_ = parser_.parse_args()
    print(args_)
    kwag_ = vars(args_).copy()
    path_ = kwag_['path']
    objective_ = kwag_['objective']
    random_seed_config_ = kwag_['random_seed_config']
    parallel_ = kwag_['parallel']
    if args_.device is None:
        del kwag_['device']
    print(kwag_)

    # Exactly one of --path or --objective must be provided
    assert (path_ is None) != (objective_ is None)

    # --- NEW: handle encoder objective without seeding loop ---
    if objective_ in ('encoder', 'transformer'):
        # Instantiate the Transformer dense-connection objective (10 epochs)
        kwag_['objective'] = EncoderBO(epochs=10)
        # Remove CLI-only fields MerCBO() doesn't expect
        for k in ('objective', 'path', 'random_seed_config', 'parallel', 'lamda'):
            kwag_.pop(k, None)
        MerCBO(objective=EncoderBO(epochs=10), n_eval=args_.n_eval, store_data=True)
        sys.exit(0)

    # --- Original seeded flows for ising/labs remain unchanged ---
    if random_seed_config_ is not None:
        assert 1 <= int(random_seed_config_) <= 25
        random_seed_config_ -= 1

    assert objective_ in ('ising', 'labs'), "Unsupported objective. Use 'ising', 'labs', or 'encoder'."

    for random_seed_config_ in range(25):
        if objective_ == 'ising':
            random_seed_pair_ = generate_random_seed_pair_ising()
            case_seed_ = sorted(random_seed_pair_.keys())[int(random_seed_config_ / 5)]
            init_seed_ = sorted(random_seed_pair_[case_seed_])[int(random_seed_config_ % 5)]
            obj = Ising(lamda=args_.lamda, random_seed_pair=(case_seed_, init_seed_))
        elif objective_ == 'labs':
            random_seed_pair_ = generate_random_seed_pair_ising()
            case_seed_ = sorted(random_seed_pair_.keys())[int(random_seed_config_ / 5)]
            init_seed_ = sorted(random_seed_pair_[case_seed_])[int(random_seed_config_ % 5)]
            obj = LABS_OBJ(random_seed_pair=(case_seed_, init_seed_))
        else:
            raise NotImplementedError

        MerCBO(objective=obj, n_eval=args_.n_eval, store_data=True)
