# Every failure in the ten tests

**Static and the running check: none.** In test 9 they started again from the beginning in loops 4, 5, 6 and 7, after every crash. That gives the right result.
"Started again" of strict is not listed: 72 crashes in test 7, 94 in test 8, 54 in test 9. "Full" and "stops" are the two settings of the tests.

| Test | Version | Loop | Crash after save | Outcome or message |
|---|---|---|---|---|
| 2 | original, strict | K-means, reaches its maximum | 6 of 6 | wrong, no error |
| 4 | original, strict | 1 affinity_propagation, full | 12 of 12 | `UnboundLocalError`: `E` has no value |
| 4 | original, strict | 3 kmeans_elkan, full | 5 of 5 | `UnboundLocalError`: `i` has no value |
| 4 | original, strict | 4 kmeans_lloyd, full | 5 of 5 | `UnboundLocalError`: `i` has no value |
| 4 | original, strict | 5 graphical_lasso, full | 4 of 4 | `UnboundLocalError`: `i` has no value |
| 4 | original, strict | 6 pls_power, full | 5 of 5 | `UnboundLocalError`: `i` has no value |
| 4 | original, strict | 7 dictionary_learning, stops | 40 of 40 | `UnboundLocalError`: `ii` has no value |
| 4 | original, strict | 7 dictionary_learning, full | 5 of 5 | `UnboundLocalError`: `ii` has no value |
| 4 | original, strict | 9 fast_ica, full | 4 of 4 | `UnboundLocalError`: `ii` has no value |
| 4 | original, strict | 10 nmf_coordinate_descent, full | 12 of 12 | `UnboundLocalError`: `n_iter` has no value |
| 4 | original, strict | 11 nmf_multiplicative, full | 12 of 12 | `UnboundLocalError`: `n_iter` has no value |
| 4 | original, strict | 13 spatial_median, full | 4 of 4 | `UnboundLocalError`: `n_iter` has no value |
| 4 | original, strict | 14 mds, full | 6 of 6 | `UnboundLocalError`: `stress` has no value |
| 4 | original, strict | 15 tsne, stops | 300 of 300 | wrong, no error |
| 4 | original, strict | 15 tsne, full | 260 of 260 | wrong, no error |
| 7 | strict | 5, full | 4 of 4 | wrong, no error |
| 7 | strict | 6, full | 5 of 5 | `UnboundLocalError`: `i` has no value |
| 7 | strict | 13, full | 4 of 4 | `UnboundLocalError`: `n_iter` has no value |
| 7 | strict | 7, both settings | no crash needed | `UnboundLocalError`: `dE` has no value |
| 8 | strict | 4, both settings | no crash needed | `UnboundLocalError`: `curr_loss` has no value |
| 8 | strict | 14, both settings | no crash needed | `AttributeError: Can't pickle local object 'projected_gradient.<locals>.<lambda>'` |
| 9 | strict | 8 TensorLy, CP | no crash needed | `UnboundLocalError`: `acc_fail` has no value |

In all crashes above, the save was the last one.
Locals: wrong in 24 crashes of test 4, 16 of test 7, 8 of test 8 and 16 of test 9. The saves are in the files in `output`.
