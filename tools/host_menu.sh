#!/usr/bin/env bash

set -u

PROJECT_ROOT="$(pwd -P)"

if [[ ! -f "$PROJECT_ROOT/config.yaml" || ! -d "$PROJECT_ROOT/training" \
    || ! -d "$PROJECT_ROOT/tools" ]]; then
    printf 'Error: run Host Menu from the self-driving-car project root.\n' >&2
    printf 'Current folder: %s\n' "$PROJECT_ROOT" >&2
    exit 1
fi

if [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
    PYTHON="$VIRTUAL_ENV/bin/python"
elif [[ -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
    PYTHON="$PROJECT_ROOT/.venv/bin/python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON="$(command -v python3)"
else
    printf 'Error: Python 3 was not found. Set up the host environment using requirements.txt.\n' >&2
    exit 1
fi

export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

pause() {
    printf '\n'
    read -r -p "Press Enter to return to the menu..." _
}

read_pi_target() {
    local entered_target
    read -r -p "Pi SSH target [karan@192.168.1.10]: " entered_target || return 1
    entered_target="${entered_target:-karan@192.168.1.10}"
    if [[ ! "$entered_target" =~ ^[A-Za-z0-9_.@:-]+$ || "$entered_target" != *@* ]]; then
        printf 'Invalid SSH target. Enter a user@host value without spaces.\n' >&2
        return 1
    fi
    PI_TARGET="$entered_target"
}

read_pi_settings() {
    local entered_path
    read_pi_target || return 1
    read -r -p "Pi project path [/home/karan/self-driving-car]: " entered_path || return 1
    entered_path="${entered_path:-/home/karan/self-driving-car}"
    if [[ ! "$entered_path" =~ ^/[A-Za-z0-9_./-]+$ ]]; then
        printf 'Invalid project path. Use an absolute path without spaces.\n' >&2
        return 1
    fi

    PI_PROJECT="$entered_path"
}

copy_sessions() {
    local listing session count=0

    if ! command -v ssh >/dev/null 2>&1 || ! command -v scp >/dev/null 2>&1; then
        printf 'Error: ssh and scp are required on the host.\n' >&2
        return 1
    fi
    if ! read_pi_settings; then
        return 1
    fi

    printf '\nFinding recorded sessions on %s...\n' "$PI_TARGET"
    if ! listing="$(ssh "$PI_TARGET" "find '$PI_PROJECT/data' -mindepth 1 -maxdepth 1 -type d -name 'session_*' -printf '%f\\n' | sort")"; then
        printf 'Could not list sessions on the Pi. Check SSH connectivity and the project path.\n' >&2
        return 1
    fi
    if [[ -z "$listing" ]]; then
        printf 'No session_* folders found on the Pi.\n'
        return 0
    fi

    mkdir -p "$PROJECT_ROOT/data"
    while IFS= read -r session; do
        [[ -n "$session" ]] || continue
        if [[ ! "$session" =~ ^session_[A-Za-z0-9_-]+$ ]]; then
            printf 'Skipping unexpected remote folder name: %s\n' "$session" >&2
            continue
        fi
        printf '\nCopying %s...\n' "$session"
        if scp -r "$PI_TARGET:$PI_PROJECT/data/$session" "$PROJECT_ROOT/data/"; then
            count=$((count + 1))
        else
            printf 'Copy failed for %s.\n' "$session" >&2
            return 1
        fi
    done <<< "$listing"

    printf '\nCopied %d session folder(s) into data/.\n' "$count"
}

run_python_step() {
    local description="$1"
    shift

    printf '\n%s\n' "$description"
    printf 'Running:'
    printf ' %q' "$PYTHON" "$@"
    printf '\n\n'
    "$PYTHON" "$@"
}

build_model() {
    local epochs

    mkdir -p "$PROJECT_ROOT/data"
    read -r -p "Training epochs [50]: " epochs || return 1
    epochs="${epochs:-50}"
    if [[ ! "$epochs" =~ ^[1-9][0-9]*$ ]]; then
        printf 'Epochs must be a positive whole number.\n' >&2
        return 1
    fi

    if ! run_python_step "Preparing a session-level train/validation split..." \
        -m training.prepare_data --data data --output data/splits.json \
        --val-fraction 0.2 --seed 42; then
        printf '\nDataset split failed; training was not started.\n' >&2
        return 1
    fi
    if ! run_python_step "Training the model..." \
        python -m training.train --epochs 50 --batch-size 32 --lr 0.001; then
        printf '\nTraining failed; evaluation was not started.\n' >&2
        return 1
    fi
    # if ! run_python_step "Evaluating models/lane-following-model.pt..." \
    #     -m training.evaluate --data data --splits data/splits.json \
    #     --model models/lane-following-model.pt; then
    #     printf '\nModel evaluation failed.\n' >&2
    #     return 1
    # fi

    printf '\nModel pipeline complete: %s/models/lane-following-model.pt\n' "$PROJECT_ROOT"
}

transfer_model() {
    local destination

    if [[ ! -f "$PROJECT_ROOT/models/lane-following-model.pt" ]]; then
        printf 'Error: models/lane-following-model.pt does not exist. Build a model first.\n' >&2
        return 1
    fi
    if ! command -v ssh >/dev/null 2>&1 || ! command -v scp >/dev/null 2>&1; then
        printf 'Error: ssh and scp are required on the host.\n' >&2
        return 1
    fi
    if ! read_pi_target; then
        return 1
    fi

    read -r -p "Pi model directory [/home/karan/self-driving-car/models/]: " destination || return 1
    destination="${destination:-/home/karan/self-driving-car/models/}"
    if [[ ! "$destination" =~ ^/[A-Za-z0-9_./-]+$ ]]; then
        printf 'Invalid destination. Use an absolute path without spaces.\n' >&2
        return 1
    fi
    destination="${destination%/}/"

    printf '\nCreating the model directory on %s...\n' "$PI_TARGET"
    if ! ssh "$PI_TARGET" "mkdir -p '$destination'"; then
        printf 'Could not access the Pi or create its models directory.\n' >&2
        return 1
    fi
    printf 'Copying models/lane-following-model.pt to %s:%s...\n' "$PI_TARGET" "$destination"
    if ! scp "$PROJECT_ROOT/models/lane-following-model.pt" "$PI_TARGET:$destination"; then
        printf 'Model transfer failed.\n' >&2
        return 1
    fi

    printf 'Model transferred. The Pi config.local.yaml was not changed.\n'
}

while true; do
    printf '\nSelf-Driving Car — Host Menu\n'
    printf '%s\n' \
        '1) Copy recorded sessions from Pi' \
        '2) Build model from recorded data (split, train, evaluate)' \
        '3) Transfer models/lane-following-model.pt to Pi' \
        '4) Exit'
    read -r -p "Choose an option: " choice || exit 0

    case "$choice" in
        1)
            copy_sessions
            pause
            ;;
        2)
            build_model
            pause
            ;;
        3)
            transfer_model
            pause
            ;;
        4)
            exit 0
            ;;
        *)
            printf 'Choose one of the listed options.\n'
            pause
            ;;
    esac
done
