#!/usr/bin/env bash
# Offline unit tests on a Mac with only the Command Line Tools installed.
# No event tap, helper process, AX calls or simulated system keystrokes.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p .build
swiftc Sources/Trailtype/{DeadKeys,DirectEdit,Engine,ReturnGate,Stages,TextBuffer}.swift \
    Tests/{Offline,main}.swift -o .build/offline-tests
.build/offline-tests

# Optional end-to-end pass with the real local helper. Still no system input.
if [[ "${1:-}" == --pipe ]]; then
    swiftc -D PIPE_TEST Sources/Trailtype/{Brain,DeadKeys,DirectEdit,Engine,ReturnGate,Stages,TextBuffer}.swift \
        Tests/{Offline,Pipe/main}.swift -o .build/pipe-tests
    .build/pipe-tests
fi
