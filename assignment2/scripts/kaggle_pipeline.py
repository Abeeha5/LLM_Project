"""
kaggle_pipeline.py
The bash script for one per-GPU pipeline of notebooks/mmcqa_a2_kaggle.ipynb (cell 5).

A pipeline is a list of steps (track, name, argv), run in order. Each step's output is appended to
its track's log. On the first step that exits non-zero, the script writes
"FAILED <name> <track> exit <code>" to that track's log and to stdout, and exits with that code;
later steps (including other tracks of the same pipeline) do not run. "done <track>" is written only
after every step of the track succeeded, and "PIPELINE OK" only at the very end.

Every step is written as `cmd >> log 2>&1 || { rc=$?; echo FAILED ...; exit "$rc"; }` (the step's
own exit code is kept). The script does not rely on `set -e`,
which bash ignores for commands inside `a && b` lists and in some subshell contexts (that is how
an earlier version logged "done" and exited 0 after train_lora.py had crashed).
"""
import shlex


def pipeline_script(steps, logs):
    """steps: [(track, name, argv)], logs: {track: log path}. Returns the bash source."""
    lines = ["set -uo pipefail", "ts() { date -Is; }"]
    last_of_track = {track: k for k, (track, _, _) in enumerate(steps)}
    started = set()
    for k, (track, name, argv) in enumerate(steps):
        log = shlex.quote(str(logs[track]))
        cmd = shlex.join([str(a) for a in argv])
        if track not in started:
            started.add(track)
            lines.append(f'echo "== $(ts) start {track}" >> {log}; echo "start {track}"')
        lines.append(f"echo \"== $(ts) {name} {track}\" >> {log}")
        lines.append(f'{cmd} >> {log} 2>&1 || {{ rc=$?; msg="FAILED {name} {track} exit $rc"; '
                     f'echo "== $(ts) $msg" >> {log}; echo "$msg"; exit "$rc"; }}')
        if last_of_track[track] == k:
            lines.append(f'echo "== $(ts) done {track}" >> {log}; echo "done {track}"')
    lines.append('echo "PIPELINE OK"')
    return "\n".join(lines) + "\n"
