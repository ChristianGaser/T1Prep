#!/usr/bin/env bash
# Batch longitudinal processing helper
# Groups time points by subject, runs inverse-consistent realignment, then per-time-point tool invocations

set -euo pipefail

SCRIPT_DIR="$(dirname "${BASH_SOURCE[0]}")"
REALIGN_SCRIPT="$SCRIPT_DIR/realign_longitudinal.sh"
WARP_SCRIPT="$SCRIPT_DIR/warp_longitudinal.sh"
MODULATE_SCRIPT="$SCRIPT_DIR/modulate_longitudinal.sh"
T1PREP_CMD="$SCRIPT_DIR/T1Prep"

# We run with nounset, but T1Prep_utils.sh is shared with scripts that don't.
# Temporarily disable nounset while sourcing to avoid unbound variable errors.
set +u
source "$SCRIPT_DIR/T1Prep_utils.sh"
set -u

USE_AMAP=0

OUT_DIR=""
DRY_RUN=0
DEBUG=0
# Which longitudinal model to apply, following CAT12's naming:
#   plasticity - rigid only; the anatomy is assumed unchanged between scans
#   ageing     - rigid, then a small low-dimensional non-linear deformation,
#                then Jacobian modulation (mwmwp1r*)
#   both       - ageing, plus the plasticity-model maps (mwp1r*) as well
LONG_MODEL="plasticity"

declare -a T1PREP_ARGS=()
declare -a TIMEPOINT_ORDER=()
declare -a TIMEPOINT_DATA=()
declare -a REALIGN_ARGS=()
declare -a WARP_ARGS=()
declare -a MODULATE_ARGS=()
declare -a SUBJECT_IDS=()
declare -a INPUT_PATHS=()
INPUT_MODE=""

die() {
    echo "ERROR: $*" >&2
    exit 1
}

trim() {
    local value="$1"
    value="${value#"${value%%[![:space:]]*}"}"
    value="${value%"${value##*[![:space:]]}"}"
    printf '%s' "$value"
}

declare -a READ_LINES_RESULT=()
read_lines_to_array() {
    local data="$1"
    READ_LINES_RESULT=()
    while IFS= read -r line; do
        [[ -n "$line" ]] || continue
        READ_LINES_RESULT+=("$line")
    done <<< "$data"
}

# The synopsis, on stderr like that of every T1Prep tool (print_usage)
usage() {
    print_usage "[options] <tp1.nii.gz> <tp2.nii.gz> [...]" \
        "--out-dir <DIR>          Output folder, or the dataset root" \
        "--long-model <MODEL>     plasticity (default), ageing or both" \
        "--t1prep-arg <STRING>    Extra argument for T1Prep (repeatable)" \
        "--realign-arg <STRING>   Extra argument for realign_longitudinal.sh" \
        "--warp-arg <STRING>      Extra argument for warp_longitudinal.sh" \
        "--modulate-arg <STRING>  Extra argument for modulate_longitudinal.sh" \
        "--dry-run                Print the steps without running them" \
        "--debug                  Keep the intermediate files and be verbose" \
        "--help                   Show the full description" \
        "--version                Show the version"
}

help() {
    cat <<'USAGE'
Batch longitudinal processing.

Usage:
    scripts/process_longitudinal.sh \
        [--out-dir /path/to/output-or-dataset-root] \
        [--long-model plasticity|ageing|both] \
        [--t1prep-arg "--flag"] \
        [--realign-arg "--opt"] [--warp-arg "--opt"] [--modulate-arg "--opt"] \
        [--dry-run] [--debug] \
        /path/to/tp1.nii.gz /path/to/tp2.nii.gz [...]
    scripts/process_longitudinal.sh --help | --version

Longitudinal models (CAT12 naming):
    plasticity  (default) Rigid realignment only. Assumes the anatomy itself is
                unchanged between scans -- appropriate for short intervals.
    ageing      Rigid realignment, then a small low-dimensional diffeomorphic
                deformation of each time point towards an unbiased subject
                average. Writes the modulated maps 'mwmwp1r<name>' (modulated
                twice: longitudinal Jacobian, then spatial normalisation).
                What only feeds them is removed after the modulation unless
                --debug is given: the per-time-point
                '<stem>_desc-longLogJacobian' (log volume ratio against the
                average) and '<stem>_desc-longDisplacement', and the native
                segmentations 'p1<name>'/'p2<name>' unless T1Prep is asked for
                them (--p). 'longitudinal_average.nii[.gz]' is written only
                with --debug. Adds a few seconds per subject.
    both        Save both models, as CAT12's "detect both models" option does:
                'mwmwp1r<name>' for ageing and 'mwp1r<name>' for plasticity,
                using CAT12's own names. The 'r' marks the realigned input, which
                keeps both distinct from T1Prep's cross-sectional 'mwp1<name>'
                in the same folder.

Notes:
    - If inputs are NIfTI files: treated as time points for a single subject.
    - If inputs are text files: each file is a time point list; each line is a subject.
    - Every step runs in order (realign, warp, T1Prep per time point,
      modulation) and the run stops at the first failure.
    - Inputs must sit in a plain folder. A BIDS 'anat/' layout is not yet
      supported by this pipeline: the realigned copies would land on top of
      the inputs, and T1Prep would be handed a directory as --long-data.
    - With --long-model both, do not pass --model via --modulate-arg; the
      pipeline sets it for each of the two runs.
    - Time points are taken in the given order.
    - Additional arguments can be supplied via repeated --*-arg flags.
    - --warp-arg and --modulate-arg are used with --long-model ageing or both.
      They forward options to warp_longitudinal.sh and modulate_longitudinal.sh,
      e.g. --modulate-arg "--modulation" --modulate-arg "nonlinear" to divide out
      head size, or --warp-arg "--apply" to also write the warped volumes.
    - If --out-dir is omitted, the output folder is derived like scripts/T1Prep.
USAGE
}

parse_args() {
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --out-dir)
                shift || die "--out-dir requires a path"
                OUT_DIR="$1"
                ;;
            --t1prep-arg)
                shift || die "--t1prep-arg needs a value"
                  T1PREP_ARGS+=("$1")
                ;;
            --realign-arg)
                shift || die "--realign-arg needs a value"
                REALIGN_ARGS+=("$1")
                ;;
            --warp-arg)
                shift || die "--warp-arg needs a value"
                WARP_ARGS+=("$1")
                ;;
            --modulate-arg)
                shift || die "--modulate-arg needs a value"
                MODULATE_ARGS+=("$1")
                ;;
            --long-model)
                shift || die "--long-model requires a value"
                case "$1" in
                    plasticity)
                        LONG_MODEL="plasticity"
                        ;;
                    ageing|aging)
                        LONG_MODEL="ageing"
                        ;;
                    both)
                        LONG_MODEL="both"
                        ;;
                    *)
                        die "--long-model must be 'plasticity', 'ageing' or 'both' (got: $1)"
                        ;;
                esac
                ;;
            --dry-run)
                DRY_RUN=1
                ;;
            --debug)
                DEBUG=1
                ;;
            --help|-h)
                help
                exit 0
                ;;
            --version|-v|-V)
                print_version
                exit 0
                ;;
            --)
                shift
                break
                ;;
            *)
                if [[ "$1" == -* ]]; then
                    usage
                    die "Unknown option: $1"
                fi
                break
                ;;
        esac
        shift || true
    done

    if [[ $# -gt 0 ]]; then
        INPUT_PATHS+=("$@")
    fi
}

is_nifti() {
    [[ "$1" =~ \.nii(\.gz)?$ ]]
}

declare -a READ_TIMEPOINT_RESULT=()
read_timepoint_to_array() {
    local tp_value="$1"
    READ_TIMEPOINT_RESULT=()

    if [[ "$INPUT_MODE" == "nifti" ]]; then
        READ_TIMEPOINT_RESULT+=("$tp_value")
        return 0
    fi

    [[ -f "$tp_value" ]] || die "Time point list file not found: $tp_value"
    while IFS= read -r line || [[ -n "$line" ]]; do
        line="$(trim "$line")"
        [[ -n "$line" ]] || continue
        READ_TIMEPOINT_RESULT+=("$line")
    done < "$tp_value"
}

validate_inputs() {
    [[ ${#INPUT_PATHS[@]} -gt 0 ]] || die "At least one input file is required"

    TIMEPOINT_ORDER=()
    TIMEPOINT_DATA=()
    for ((tp_idx = 0; tp_idx < ${#INPUT_PATHS[@]}; tp_idx++)); do
        local tp_label
        tp_label="tp$(printf '%02d' "$((tp_idx + 1))")"
        TIMEPOINT_ORDER+=("$tp_label")
        TIMEPOINT_DATA+=("${INPUT_PATHS[$tp_idx]}")
    done

    if is_nifti "${INPUT_PATHS[0]}"; then
        INPUT_MODE="nifti"
        for p in "${INPUT_PATHS[@]}"; do
            is_nifti "$p" || die "Mixed inputs: all inputs must be NIfTI files, or all must be list files"
        done
    else
        INPUT_MODE="list"
    fi

    [[ -x "$REALIGN_SCRIPT" ]] || die "Realignment script not executable: $REALIGN_SCRIPT"
    if [[ "$LONG_MODEL" == "both" ]] && [[ " ${MODULATE_ARGS[*]-} " == *" --model "* ]]; then
        die "--long-model both runs the modulation once per model; do not also pass --model via --modulate-arg"
    fi
    if [[ "$LONG_MODEL" != "plasticity" ]]; then
        [[ -x "$WARP_SCRIPT" ]] || die "Warp script not executable: $WARP_SCRIPT"
        [[ -x "$MODULATE_SCRIPT" ]] || die "Modulation script not executable: $MODULATE_SCRIPT"
    fi

    read_timepoint_to_array "${TIMEPOINT_DATA[0]}"
    SUBJECT_COUNT=${#READ_TIMEPOINT_RESULT[@]}
    [[ $SUBJECT_COUNT -gt 0 ]] || die "No subjects detected in first time point"

    for tp_idx in "${!TIMEPOINT_ORDER[@]}"; do
        local tp_label="${TIMEPOINT_ORDER[$tp_idx]}"
        read_timepoint_to_array "${TIMEPOINT_DATA[$tp_idx]}"
        [[ ${#READ_TIMEPOINT_RESULT[@]} -eq $SUBJECT_COUNT ]] || die "Time point '$tp_label' has ${#READ_TIMEPOINT_RESULT[@]} entries but expected $SUBJECT_COUNT"
    done

    SUBJECT_IDS=()
    for ((i = 1; i <= SUBJECT_COUNT; i++)); do
        SUBJECT_IDS+=("subject_$(printf '%02d' "$i")")
    done
}

run_step() {
    if (( DRY_RUN )); then
        echo "DRY-RUN: $*"
    else
        if (( DEBUG )); then
            echo "$@"
        fi
        "$@"
    fi
}

# True if the T1Prep arguments ask for the native segmentations themselves:
# --p, its alias --native-seg, or --fmriprep, which implies it.  Otherwise the
# modulation is the only reason they are written.
t1prep_args_save_p() {
    local arg
    for arg in "${T1PREP_ARGS[@]+"${T1PREP_ARGS[@]}"}"; do
        case "$arg" in
            --p|--native-seg|--fmriprep) return 0 ;;
        esac
    done
    return 1
}

# The T1Prep step runs the orchestrator sitting next to this script, so the
# whole family stays on one version.  In source-tree mode that orchestrator
# needs the project-managed venv at <repo>/env and asks an interactive Y/N
# question when it is missing -- which would stall a batch run *after* the
# realignment has already cost minutes.  Check it up front instead.
# (The realign/warp/modulate wrappers are lighter and fall back to whichever
# interpreter has t1prep installed, so they are not affected.)
check_t1prep_cmd() {
    [[ -x "$T1PREP_CMD" ]] || die "T1Prep not found next to this script: $T1PREP_CMD"

    if [[ "${T1PREP_INSTALLED:-0}" -ne 1 && ! -d "${T1prep_env:-}" ]]; then
        echo "ERROR: the T1Prep step needs the project-managed Python environment," >&2
        echo "       which does not exist: ${T1prep_env:-}" >&2
        echo "" >&2
        echo "Either create it once:" >&2
        echo "    ${T1PREP_CMD} --install" >&2
        echo "or run the pip-installed tools from <venv>/bin instead of this" >&2
        echo "source checkout ('pip install T1Prep' ships this script there too)." >&2
        exit 1
    fi
}

process_subjects() {
    # T1Prep_utils.sh only defines the colour variables when stdout is a TTY,
    # so under `set -u` a piped or logged run would abort here.
    echo "${BOLD:-}${RED:-}"
    echo -----------------------------------------------------------------------------------
    echo This code is still experimental and not yet optimized for VBM!
    echo -----------------------------------------------------------------------------------
    echo "${NC:-}"
    
    for ((idx = 0; idx < SUBJECT_COUNT; idx++)); do
        local -a subject_tp_paths=()
        for tp_idx in "${!TIMEPOINT_ORDER[@]}"; do
            read_timepoint_to_array "${TIMEPOINT_DATA[$tp_idx]}"
            subject_tp_paths+=("${READ_TIMEPOINT_RESULT[$idx]}")
        done

        local first_tp="${subject_tp_paths[0]}"
        [[ -f "$first_tp" ]] || die "Input file not found: $first_tp"

        # Derive output folder like scripts/T1Prep.
        t1prep_output_folder_from_input "$first_tp" "${OUT_DIR:-}" "${T1PREP_VERSION}" "${USE_AMAP}"

        local subject_root="$outdir0"
        local mri_dir
        local surf_dir
        if [[ "${use_subfolder}" -eq 0 ]]; then
            mri_dir="$outdir0"
            surf_dir="$outdir0"
        else
            mri_dir="$outdir0/mri"
            surf_dir="$outdir0/surf"
        fi

        # A BIDS 'anat/' layout (use_subfolder=0) has never worked here: the
        # realigned copies would be written on top of the inputs, T1Prep would
        # be handed '.' as --long-data, and the seeded surface would use 'lh.'
        # where BIDS derivatives use '-L'.  Refuse up front rather than after
        # minutes of skull-stripping.
        if [[ "${use_subfolder}" -eq 0 ]]; then
            die "BIDS 'anat/' input layout is not yet supported by the longitudinal pipeline (input: $first_tp). Copy the time points into a plain folder and rerun."
        fi

        mkdir -p "$mri_dir"

        echo "Processing -> $subject_root"

        local -a realign_cmd=(
            "$REALIGN_SCRIPT"
            --use-skullstrip
            --inverse-consistent
            --update-headers
            --sample-strategy gradient
            --inputs
        )
        # Add per-timepoint subfolders to avoid collisions for non-BIDS inputs
        # We use the auto-generated timepoint labels (tp01, tp02, ...) as subfolder names
        #local -a realign_subfolders=("${TIMEPOINT_ORDER[@]}")
        realign_cmd+=("${subject_tp_paths[@]}")

        for tp_idx in "${!TIMEPOINT_ORDER[@]}"; do
            if [[ "${use_subfolder}" -eq 1 ]]; then
                realign_subfolders[$tp_idx]=$(dirname "${subject_tp_paths[$tp_idx]}")"/mri"
            else
                realign_subfolders[$tp_idx]=$(dirname "${subject_tp_paths[$tp_idx]}")
            fi
        done
        # Safety for --update-headers: the realigned copy keeps the input's
        # basename, so its destination must never be the input's own folder.
        # (The Python side refuses this too; checking here is cheaper.)
        for tp_idx in "${!TIMEPOINT_ORDER[@]}"; do
            # Resolve via the target's parent so the check has no side effect.
            local target="${realign_subfolders[$tp_idx]}"
            if [[ "$(cd "$(dirname "${subject_tp_paths[$tp_idx]}")" && pwd)" == "$(cd "$(dirname "$target")" && pwd)/$(basename "$target")" ]]; then
                die "Refusing to realign with --update-headers into the input's own folder: ${realign_subfolders[$tp_idx]}"
            fi
        done
        run_step "${REALIGN_SCRIPT}" --use-skullstrip --inverse-consistent --update-headers --inputs "${subject_tp_paths[@]}" --out-dir "./" --out-subfolders "${realign_subfolders[@]}" "${REALIGN_ARGS[@]+"${REALIGN_ARGS[@]}"}"

        # Ageing model: the rigid stage above removes position, but an ageing
        # brain also changes shape between scans.  Estimate that residual as one
        # small low-dimensional diffeomorphism per time point towards an
        # unbiased subject average, and keep its log Jacobian -- the per-voxel
        # log volume ratio that longitudinal VBM runs statistics on.
        #
        # This writes the deformations and their Jacobians alongside the
        # realigned volumes; the modulation stage after the T1Prep loop turns
        # them into the maps a VBM analysis is run on.  It deliberately does not
        # redirect what T1Prep is given below: warping a time point onto the
        # average would make its segmentation and surfaces describe the average
        # anatomy rather than that time point's own.  Pass --warp-arg --apply to
        # also write the warped volumes.
        if [[ "$LONG_MODEL" != "plasticity" ]]; then
            local -a realigned_paths=()
            for tp_idx in "${!TIMEPOINT_ORDER[@]}"; do
                realigned_paths+=("${realign_subfolders[$tp_idx]}/$(basename "${subject_tp_paths[$tp_idx]}")")
            done
            # Nothing downstream reads the subject average, so only --debug
            # writes it (into the working directory, which is --out-dir here).
            local -a warp_debug=()
            if (( DEBUG )); then
                warp_debug+=(--save-template)
            fi
            run_step "${WARP_SCRIPT}" --inputs "${realigned_paths[@]}" --out-dir "./" \
                --out-subfolders "${realign_subfolders[@]}" \
                "${warp_debug[@]+"${warp_debug[@]}"}" \
                --save-displacement --use-skullstrip \
                "${WARP_ARGS[@]+"${WARP_ARGS[@]}"}"
        fi

        # Compute Mid_surface filename for the first timepoint to use as initial surface
        local first_tp_path="${subject_tp_paths[0]}"
        local first_bname=$(basename "$first_tp_path")
        first_bname="${first_bname%.nii.gz}"
        first_bname="${first_bname%.nii}"
        
        # Determine BIDS naming and hemisphere notation like T1Prep does
        local first_hemi_lh="lh"
        local first_hemi_rh="rh"
        if [[ "${outdir0}" == *"/derivatives/"* ]]; then
            first_hemi_lh="-L"
            first_hemi_rh="-R"
        fi
        
        i=0
        for tp_idx in "${!TIMEPOINT_ORDER[@]}"; do
            local tp_path="${subject_tp_paths[$tp_idx]}"

            # Build T1Prep command cleanly
            local -a t1prep_cmd=("$T1PREP_CMD")
            if [[ -n "${OUT_DIR}" ]]; then
                t1prep_cmd+=(--out-dir "$OUT_DIR")
            fi
            # save_p is off by default, but the modulation stage needs the
            # native segmentation of every time point.
            if [[ "$LONG_MODEL" != "plasticity" ]] && ! t1prep_args_save_p; then
                t1prep_cmd+=(--p)
            fi
            if (( ${#T1PREP_ARGS[@]} )); then
                t1prep_cmd+=("${T1PREP_ARGS[@]}")
            fi

            # Derive per-timepoint long-data location
            local tp_long_data
            if [[ "${use_subfolder}" -eq 0 ]]; then
                tp_long_data="."
            else
                tp_long_data=$(dirname "$tp_path")"/mri/"$(basename "$tp_path")
            fi
            t1prep_cmd+=(--long-data "$tp_long_data" "$tp_path")

            # For subsequent timepoints, seed with initial surface from tp01 and skip segmentation
            if [[ "${i}" -gt 0 ]]; then
                local initial_surf_lh="${surf_dir}/lh.central.${first_bname}.gii"
                t1prep_cmd+=(--initial-surf "$initial_surf_lh")
            fi

            run_step "${t1prep_cmd[@]}"
            i=$((i + 1))  # ((i++)) is a failure at i=0, which ends the script under set -e
        done

        # Modulation closes the model: each time point's own tissue map is
        # scaled by its longitudinal Jacobian (ageing) or left as is
        # (plasticity), and carried to MNI through a single normalisation shared
        # by the whole series.  This has to come after the loop because it
        # needs every time point's segmentation and deformation field to exist.
        if [[ "$LONG_MODEL" != "plasticity" ]]; then
            local -a modulate_dirs=()
            local -a modulate_names=()
            for tp_idx in "${!TIMEPOINT_ORDER[@]}"; do
                local tp_path="${subject_tp_paths[$tp_idx]}"
                # Ask T1Prep's own helper where that time point's outputs went,
                # rather than reimplementing the derivation here.
                t1prep_output_folder_from_input "$tp_path" "${OUT_DIR:-}" "${T1PREP_VERSION}" "${USE_AMAP}"
                if [[ "${use_subfolder}" -eq 0 ]]; then
                    modulate_dirs+=("$outdir0")
                else
                    modulate_dirs+=("$outdir0/mri")
                fi
                modulate_names+=("$bname")
            done
            # The tissue maps and y_ fields are in T1Prep's output folders, but
            # the warp stage ran before T1Prep and wrote its displacement and
            # log Jacobian beside the realigned volumes instead, so the two
            # directory lists are not the same.
            local -a models=("ageing")
            if [[ "$LONG_MODEL" == "both" ]]; then
                models=("ageing" "plasticity")
            fi
            for model in "${models[@]}"; do
                run_step "${MODULATE_SCRIPT}" \
                    --model "$model" \
                    --mri-dirs "${modulate_dirs[@]}" \
                    --long-dirs "${realign_subfolders[@]}" \
                    --names "${modulate_names[@]}" \
                    --out-dir "./" --out-subfolders "${modulate_dirs[@]}" \
                    "${MODULATE_ARGS[@]+"${MODULATE_ARGS[@]}"}"
            done

            # The displacement and log Jacobian only carry the warp stage's
            # result to the modulation, which has now used them, and so do the
            # native segmentations unless T1Prep was asked for them.  --debug
            # keeps them, and so does a failed run, which stops before this
            # point.
            if (( ! DEBUG )); then
                for tp_idx in "${!TIMEPOINT_ORDER[@]}"; do
                    local stem
                    stem=$(basename "${subject_tp_paths[$tp_idx]}")
                    stem="${stem%.nii.gz}"
                    stem="${stem%.nii}"
                    local long_stem="${realign_subfolders[$tp_idx]}/${stem}_desc-long"
                    run_step rm -f "${long_stem}LogJacobian".nii{,.gz} \
                        "${long_stem}Displacement".nii{,.gz}
                    if ! t1prep_args_save_p; then
                        # p3 as well: --csf adds it to whatever --p writes
                        local native="${modulate_dirs[$tp_idx]}"
                        local name="${modulate_names[$tp_idx]}"
                        run_step rm -f "${native}/p"{1,2,3}"${name}".nii{,.gz} \
                            "${native}/${name}_label-"{GM,WM,CSF}_probseg.nii{,.gz}
                    fi
                done
            fi
        fi
    done
}

main() {
    # Called with nothing at all: the synopsis, as every T1Prep tool does
    if [[ $# -eq 0 ]]; then
        usage
        exit 1
    fi
    parse_args "$@"
    validate_inputs
    check_t1prep_cmd
    process_subjects
}

main "$@"
