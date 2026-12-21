#!/usr/bin/env bash

set -u

DEFAULT_MAX_THROTTLE="0.40"
while (($#)); do
    case "$1" in
        --max-throttle)
            if (($# < 2)); then
                printf 'Error: --max-throttle requires a value.\n' >&2
                exit 2
            fi
            DEFAULT_MAX_THROTTLE="$2"
            shift 2
            ;;
        *)
            printf 'Usage: %s [--max-throttle VALUE]\n' "$0" >&2
            exit 2
            ;;
    esac
done

valid_throttle() {
    [[ "$1" =~ ^(0?([.][0-9]+)?|0?1([.]0+)?)$ ]] \
        && awk -v value="$1" 'BEGIN { exit !(value > 0 && value <= 0.40) }'
}

if ! valid_throttle "$DEFAULT_MAX_THROTTLE"; then
    printf 'Error: --max-throttle must be greater than 0 and no more than 0.40.\n' >&2
    exit 2
fi

PROJECT_ROOT="$(pwd -P)"

if [[ ! -f "$PROJECT_ROOT/config.yaml" || ! -d "$PROJECT_ROOT/recording" \
    || ! -d "$PROJECT_ROOT/driving" || ! -d "$PROJECT_ROOT/tools" ]]; then
    printf 'Error: run Pit Lane from the self-driving-car project root.\n' >&2
    printf 'Current folder: %s\n' "$PROJECT_ROOT" >&2
    exit 1
fi

if [[ ! -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
    if ! command -v python3 >/dev/null 2>&1; then
        printf 'Error: python3 was not found; install Python and python3-venv first.\n' >&2
        exit 1
    fi

    printf 'Creating the project virtual environment at %s/.venv...\n' "$PROJECT_ROOT"
    if ! python3 -m venv --system-site-packages .venv; then
        printf 'Error: could not create the virtual environment. On Raspberry Pi OS, install python3-venv and try again.\n' >&2
        exit 1
    fi
fi

if [[ ! -x "$PROJECT_ROOT/.venv/bin/python" ]]; then
    printf 'Error: project virtual environment was created without .venv/bin/python.\n' >&2
    exit 1
fi
PYTHON="./.venv/bin/python"

export PYTHONPATH="$PROJECT_ROOT${PYTHONPATH:+:$PYTHONPATH}"

pause() {
    printf '\n'
    read -r -p "Press Enter to return to the menu..." _
}

run_command() {
    printf '\n'
    printf 'Running:'
    printf ' %q' "$@"
    printf '\n\n'
    "$@"
    status=$?
    if (( status != 0 )); then
        printf '\nCommand exited with status %d.\n' "$status"
    fi
    pause
}

confirm_hardware() {
    local answer
    printf 'Hardware control can move the car. Lift the drive wheels and keep a power disconnect within reach.\n'
    read -r -p "Type 'yes' to continue: " answer
    [[ "$answer" == "yes" ]]
}

cleanup_sessions() {
    local session_dir answer
    local -a session_dirs=()

    if [[ -d "$PROJECT_ROOT/data" ]]; then
        for session_dir in "$PROJECT_ROOT"/data/*; do
            if [[ -d "$session_dir/frames" && -f "$session_dir/labels.csv" ]]; then
                session_dirs+=("$session_dir")
            fi
        done
    fi

    if ((${#session_dirs[@]} == 0)); then
        printf 'No recorded session folders found in data/.\n'
        pause
        return
    fi

    printf '\nRecorded sessions:\n'
    printf '  %s\n' "${session_dirs[@]##*/}"
    printf '%s\n' \
        '1) Review and delete sessions one by one' \
        '2) Delete all listed sessions' \
        '3) Cancel'
    read -r -p "Choose a cleanup option: " answer || return

    case "$answer" in
        1)
            for session_dir in "${session_dirs[@]}"; do
                read -r -p "Delete 'data/${session_dir##*/}'? [y/N]: " answer || return
                case "$answer" in
                    y|Y|yes|YES)
                        if rm -rf -- "$session_dir"; then
                            printf 'Deleted data/%s\n' "${session_dir##*/}"
                        else
                            printf 'Could not delete data/%s\n' "${session_dir##*/}" >&2
                        fi
                        ;;
                    *)
                        printf 'Kept data/%s\n' "${session_dir##*/}"
                        ;;
                esac
            done
            ;;
        2)
            printf 'This will permanently delete all listed recorded sessions.\n'
            read -r -p "Type 'clear' to continue: " answer || return
            if [[ "$answer" == "clear" ]]; then
                for session_dir in "${session_dirs[@]}"; do
                    if rm -rf -- "$session_dir"; then
                        printf 'Deleted data/%s\n' "${session_dir##*/}"
                    else
                        printf 'Could not delete data/%s\n' "${session_dir##*/}" >&2
                    fi
                done
            else
                printf 'Cleanup cancelled; no sessions were deleted.\n'
            fi
            ;;
        3)
            printf 'Cleanup cancelled.\n'
            ;;
        *)
            printf 'Choose one of the listed cleanup options.\n'
            ;;
    esac
    pause
}

while true; do
    printf '\nSelf-Driving Car — Pit Lane\n'
    printf '%s\n' \
        '1) Run autonomously' \
        '2) Drive to Record' \
        '3) Clean up recorded sessions' \
        '4) Exit'
    read -r -p "Choose an option: " choice || exit 0

    case "$choice" in
        1)
            read -r -p "Model path [models/lane-following-model.pt]: " model
            model="${model:-models/lane-following-model.pt}"
            read -r -p "Max throttle [$DEFAULT_MAX_THROTTLE]: " throttle
            throttle="${throttle:-$DEFAULT_MAX_THROTTLE}"
            if ! valid_throttle "$throttle"; then
                printf 'Invalid throttle cap. Enter a value greater than 0 and no more than 0.40.\n'
                pause
            elif confirm_hardware; then
                run_command "$PYTHON" -m driving.drive --model "$model" \
                    --enable-motors --max-throttle "$throttle"
            else
                printf 'Motor-enabled drive cancelled.\n'
            fi
            ;;
        2)
            printf 'Manual drive-and-record mode: keep the area clear, test with wheels lifted first, and keep a physical power disconnect within reach.\n'
            run_command "$PYTHON" -m recording.record --drive
            ;;
        3)
            cleanup_sessions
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
