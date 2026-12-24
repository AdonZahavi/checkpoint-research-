"""Exercise the fresh-result contracts trusted by Pythia on the tested libraries."""
import numpy as np

import als
import bayes
import dqn
import forest
import gmm
import hmm
import logistic
import lora
import mlp
import poly
import tree
import tree_routed
from cases import make_case


def check_fresh(function, *args):
    arrays = [a for a in args if isinstance(a, np.ndarray)]
    original = [a.copy() for a in arrays]
    first = function(*args)
    second = function(*args)
    for result in (first, second):
        assert isinstance(result, np.ndarray) and np.isfinite(result).all()
        assert all(not np.shares_memory(result, a) for a in arrays)
    assert not np.shares_memory(first, second)
    np.testing.assert_array_equal(first, second)
    for a, before in zip(arrays, original):
        np.testing.assert_array_equal(a, before)
    return first


def check_helpers():
    for dataset in ("256", "real"):
        for seed in (11, 29, 47):
            (x, y, seeds, _, depth), _, _ = make_case("forest", dataset, seed, 5)
            check_fresh(forest.fit_tree, x, y, seeds, 1, depth)
            (x, w, m, v, _), _, _ = make_case("gmm", dataset, seed, 5)
            r = check_fresh(gmm.responsibilities, x, w, m, v)
            np.testing.assert_allclose(r.sum(axis=1), 1.0)
            check_fresh(gmm.diagonal_variances, x, r, m, r.sum(axis=0))
            (x, _, a, b, _, _), _, _ = make_case("mlp", dataset, seed, 5)
            hidden = check_fresh(mlp.tanh, x @ a)
            check_fresh(mlp.sigmoid, hidden @ b)
            check_fresh(mlp.column_sums, hidden)
            (x, y, splitter, _, depth), _, _ = make_case("tree", dataset, seed, 5)
            rows = check_fresh(tree.all_rows, y)
            packed = check_fresh(tree.node_split, x, y, rows, splitter, 0, 0, depth)
            assert packed[0] >= 0
            check_fresh(tree.splitter_state, packed)
            for left in (0, 1):
                check_fresh(tree.side, x, rows, packed, left)
            check_fresh(tree.empty_table, 127)
            table = tree.empty_table(127)
            table[0] = (-1, -1, packed[0], packed[1], packed[2])
            check_fresh(tree_routed.node_rows, x, table, 0)
            (x, y, _, class_count, _, size), _, _ = make_case("bayes", dataset, seed, 32)
            rows = check_fresh(bayes.batch_rows, x, 1, size)
            targets = check_fresh(bayes.batch_targets, y, 1, size, class_count)
            check_fresh(bayes.word_totals, targets, rows)
            check_fresh(bayes.class_totals, targets)
            (x, _, w, _, _), _, _ = make_case("logistic", dataset, seed, 5)
            check_fresh(logistic.column_sums, check_fresh(logistic.sigmoid, x @ w))
            (x, _, _, _, _), _, _ = make_case("poly", dataset, seed, 5)
            check_fresh(poly.column_sums, check_fresh(poly.expand, x))
            (r, m, items, _, reg), _, _ = make_case("als", dataset, seed, 5)
            users = check_fresh(als.solve_rows, r, m, items, reg)
            check_fresh(als.solve_rows, check_fresh(als.columns, r), check_fresh(als.columns, m), users, reg)
            check_fresh(als.no_users, r, items)
            (obs, start, trans, emit, _), _, _ = make_case("hmm", dataset, seed, 5)
            alphas = check_fresh(hmm.forward, obs, start, trans, emit)
            betas = check_fresh(hmm.backward, obs, trans, emit, alphas)
            gamma = check_fresh(hmm.state_posteriors, alphas, betas)
            np.testing.assert_allclose(gamma.sum(axis=2), 1.0)
            check_fresh(hmm.row_normalized, check_fresh(hmm.transition_counts, obs, trans, emit, alphas, betas))
            check_fresh(hmm.start_estimate, gamma)
            check_fresh(hmm.emission_estimate, obs, gamma, emit)
            (tokens, y, fq, fk, fv, head, qd, vd, _, _), _, _ = make_case("lora", dataset, seed, 5)
            up = check_fresh(lora.no_adapter, fq, qd)
            queries = check_fresh(lora.adapted_projection, tokens, fq, up, qd)
            keys = check_fresh(lora.frozen_projection, tokens, fk)
            weights = check_fresh(lora.attention, queries, keys)
            np.testing.assert_allclose(weights.sum(axis=2), 1.0)
            error = check_fresh(lora.sigmoid, check_fresh(lora.pooled, weights, queries) @ head) - y
            check_fresh(lora.weight_gradient, tokens, check_fresh(lora.values_gradient, error, head, weights))
            check_fresh(lora.queries_gradient, error, head, weights, queries, keys)
            (world, w1, w2, capacity, _, _), _, _ = make_case("dqn", dataset, seed, 5)
            b1, b2 = np.zeros(w1.shape[1]), np.zeros(w2.shape[1])
            noise = check_fresh(dqn.draws, world, 3)
            situation = check_fresh(dqn.first_situation, world)
            memory = check_fresh(dqn.empty_memory, capacity)
            record = check_fresh(dqn.move, world, situation, w1, b1, w2, b2, noise, 3)
            memory[0] = record
            check_fresh(dqn.following, world, situation, record, noise)
            batch = check_fresh(dqn.minibatch, memory, noise, 0)
            hidden = check_fresh(dqn.hidden_layer, batch, w1, b1)
            goal = check_fresh(dqn.targets, world, batch, w1, b1, w2, b2)
            error = check_fresh(dqn.output_error, batch, hidden, w2, b2, goal)
            check_fresh(dqn.column_sums, error)
            check_fresh(dqn.active, hidden)
            check_fresh(dqn.observations, batch)
            check_fresh(dqn.q_values, batch[:, :4], w1, b1, w2, b2)
            for step in (0, 24):
                check_fresh(dqn.synced, w1, w2 @ w2.T @ w1.T @ w1, world, step)
    return {"data": ["256", "real"], "seeds": [11, 29, 47],
            "functions": ["fit_tree", "responsibilities", "diagonal_variances",
                          "tanh", "sigmoid", "column_sums",
                          "tree.node_split", "tree.splitter_state", "tree.side", "tree.empty_table",
                          "tree.all_rows", "tree_routed.node_rows",
                          "bayes.batch_rows", "bayes.batch_targets", "bayes.word_totals",
                          "bayes.class_totals", "logistic.sigmoid", "logistic.column_sums",
                          "poly.expand", "poly.column_sums",
                          "als.solve_rows", "als.columns", "als.no_users",
                          "hmm.forward", "hmm.backward", "hmm.state_posteriors", "hmm.transition_counts",
                          "hmm.start_estimate", "hmm.row_normalized", "hmm.emission_estimate",
                          "lora.adapted_projection", "lora.frozen_projection", "lora.attention", "lora.pooled",
                          "lora.sigmoid", "lora.values_gradient", "lora.queries_gradient",
                          "lora.weight_gradient", "lora.no_adapter",
                          "dqn.draws", "dqn.first_situation", "dqn.empty_memory", "dqn.move", "dqn.following",
                          "dqn.minibatch", "dqn.hidden_layer", "dqn.targets", "dqn.output_error",
                          "dqn.column_sums", "dqn.active", "dqn.observations", "dqn.q_values", "dqn.synced"], "passed": True}
