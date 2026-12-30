# Floating point design studies

Nothing in this folder is part of a proof. These scripts were used to choose constants
for the certified controller and to look for the break-away path. Run them from inside
this folder. They are single threaded except `rim_game_1d.py`, which uses at most four
threads at below-normal priority.

- `escape_explore.py`, `escape_opt.py`: reach of the instrument in the frame of shaft 1 and the break-away path.
- `static_map2.py`, `static_map4.py`: memoryless rim maps in the one-coordinate local model.
- `rim_design.py`: rim profile on the true optics.
- `inner_study.py`, `inner_table.py`, `inner_tune.py`, `inner_tune2.py`: sensitivities of the two-shaft inverse and director tuning. `inner_tune2.py` (a pursuit that never crosses the back direction) came out worse and is not used.
- `tune_cert.py`: float search over the director rate and window on the certified cell data.
- `proto.py`, `proto_run.py`: first prototype of the controller.
- `rim_game_1d.py`: coarse value iteration for a one-coordinate rim game. Inconclusive at the resolution tried.
