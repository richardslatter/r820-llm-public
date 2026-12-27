#!/bin/bash
# serve.sh CLIENT ARGS...: builds r820d, runs it on the R820 under the lock on port 8090 while CLIENT (a local command, given
# the URL as its last argument) runs here. env: OPTS="server options", LIMIT=seconds
cd "$(dirname "$0")/.." || exit 1
R=${R820:?set R820=user@host, the server}; D=rx/engine
env ENVS= tests/build.sh r820d || exit 1
ssh $R "cd ~/$D && flock ~/rx/lock env $ENVS timeout ${LIMIT:-90} ./build/r820d --port 8090 $OPTS > serve.log 2>&1; echo \"server rc=\$?\" >> serve.log" &
job=$! # it may first wait for the lock
while kill -0 $job 2>/dev/null; do curl -s -m 1 http://${R#*@}:8090/health | grep -q ok && break; sleep 0.3; done
"$@" http://${R#*@}:8090; rc=$?
ssh $R "pkill -TERM -x r820d; for i in \$(seq 1 40); do pgrep -x r820d >/dev/null || break; sleep 0.2; done; tail -${LOG:-12} ~/$D/serve.log"
wait; exit $rc
