"""Copy nn-pipeline state (checkpoints, results, cached time features) from one Modal workspace's Volume to another's.
A DISABLED workspace's Volume stays readable, so this rescues in-flight work after a spend-limit shutdown.
Usage:  python migrate.py <from_profile> <to_profile> [volume=sid-sharechat] [path=nn]
Then relaunch the same wave on the new profile: finished jobs are skipped, partial seeds resume from their last epoch.
"""
import os, sys, subprocess, tempfile
src, dst = sys.argv[1], sys.argv[2]
vol = sys.argv[3] if len(sys.argv) > 3 else "sid-sharechat"
path = sys.argv[4] if len(sys.argv) > 4 else "nn"
tmp = tempfile.mkdtemp(prefix="nn_migrate_")
def run(profile, *args):
    env = dict(os.environ, MODAL_PROFILE=profile, PYTHONIOENCODING="utf-8", PYTHONUTF8="1", MSYS_NO_PATHCONV="1")
    print(profile, " ".join(args), flush=True)
    subprocess.run([sys.executable, "-m", "modal", "volume", *args], env=env, check=True)
run(src, "get", "--force", vol, path, tmp)
run(dst, "create", vol) if subprocess.run([sys.executable, "-m", "modal", "volume", "list"], env=dict(os.environ, MODAL_PROFILE=dst),
                                          capture_output=True, text=True).stdout.find(vol) < 0 else None
run(dst, "put", "--force", vol, os.path.join(tmp, path), path)
print("migrated", path, "from", src, "to", dst, "via", tmp)
