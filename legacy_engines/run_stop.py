"""run_stop.py <engine dir> <config> <stop_fit> <stop_epoch>

Runs the engine's scripts/benchmark.py on <config>, exactly as run.sh does, but ends the process
(os._exit, like a kill) right after CheckpointCallback has saved the checkpoint of epoch index
<stop_epoch> in the <stop_fit>-th fit of the process (fits counted from 1 by their epoch-0 call).
Nothing before that point changes, so the checkpoint folder is left exactly as a process killed
between that checkpoint and the next one would leave it. Used to recreate the state an original
run was in when it was killed, before the restart that resumed from it.
"""
import os, runpy, sys
engine, config, stop_fit, stop_epoch = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
sys.path.insert(0, engine)
os.chdir(engine)
import src
assert src.__file__.startswith(engine), src.__file__
print('engine:', src.__file__, flush=True)
from src.training.callbacks.callbacks import CheckpointCallback
orig = CheckpointCallback.on_epoch_end
state = {'fits': 0, 'run_ids': 0}
orig_set = CheckpointCallback.set_run_id
def set_run_id(self, run_id):
    state['run_ids'] += 1
    return orig_set(self, run_id)
def on_epoch_end(self, epoch, logs):
    if epoch == 0:
        state['fits'] += 1
    out = orig(self, epoch, logs)
    if state['fits'] == stop_fit and epoch == stop_epoch:
        print(f'STOP after checkpoint of fit {state["fits"]} epoch index {epoch} '
              f'(set_run_id calls {state["run_ids"]}, run_id {self.current_id})', flush=True)
        sys.stdout.flush(); sys.stderr.flush()
        os._exit(0)
    return out
CheckpointCallback.on_epoch_end = on_epoch_end
CheckpointCallback.set_run_id = set_run_id
sys.argv = ['scripts/benchmark.py', '--config', config]
runpy.run_path('scripts/benchmark.py', run_name='__main__')
print(f'ENDED WITHOUT STOP: fits {state["fits"]}', flush=True)
