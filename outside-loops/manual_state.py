"""What each of the 8 drawn loops must save, decided by reading the original scikit-learn code.

Committed before Pythia had accepted any of these loops, so its choice could not influence the lists.
One reader (Claude) wrote them. The test plan asks for a second reader, which has not happened yet.

Recovery model: a new process calls the function again with the original inputs. Everything before
the loop runs again, the saved names are put back, and the loop continues with the next update.
A name is needed if its value is read later and running the code before the loop does not restore it.

  loop     needed by the next update
  after    needed only by the code after the loop. It matters when the crash comes after the last
           save, because then no update runs again. The loop variable belongs here when it is returned
"""

MANUAL = {
    # A and R are the messages, e the last `convergence_iter` rows of the convergence test.
    # tmp is rebuilt from A and S. S is changed only before the loop, from inputs that are the same
    # again. The code after the loop reads E.
    "affinity_propagation": {"loop": ["A", "R", "e"], "after": ["E", "it"]},
    # H_sum, HHt and XHt are None at the end of every update when update_H is True (tested case).
    # With update_H=False they are caches that can be computed again.
    "nmf_multiplicative": {"loop": ["W", "H", "previous_error"], "after": ["n_iter"]},
    # The random start Q is drawn before the loop. `_` is assigned again after the loop.
    "range_finder": {"loop": ["Q"], "after": []},
    # sub_covariance is overwritten completely at idx == 0. d_gap is read by the for-else warning.
    "graphical_lasso": {"loop": ["covariance_", "precision_", "costs"], "after": ["d_gap", "i"]},
    # W is an input that compiled code changes in place, and it is returned. violation_init is set
    # by the first update. rng is used only with shuffle=True (the default is False, tested case).
    "nmf_coordinate_descent": {"loop": ["W", "Ht", "violation_init"], "after": ["n_iter"]},
    # After a full update spatial_median and spatial_median_old are the same array.
    "spatial_median": {"loop": ["spatial_median_old"], "after": ["spatial_median", "n_iter"]},
    "ortho_rotation": {"loop": ["rotation_matrix", "var"], "after": []},
    # labels_old equals labels after a full update, but the next update compares two separate arrays.
    # The two distance arrays follow from centers but are computed at the end of an update.
    # centers_new, weight_in_clusters and center_shift are overwritten completely by the next update.
    "kmeans_elkan": {"loop": ["centers", "labels", "labels_old", "upper_bounds", "lower_bounds",
                              "center_half_distances", "distance_next_center"], "after": ["i"]},
}
