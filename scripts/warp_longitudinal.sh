#!/usr/bin/env bash
# Non-linear registration of a longitudinal series: runs t1prep.warp_longitudinal
# with the interpreter T1Prep_utils.sh finds.  The full help is the module's.

set -e

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/T1Prep_utils.sh
source "${script_dir}/T1Prep_utils.sh"

# The synopsis, on stderr like that of every T1Prep tool (print_usage)
usage() {
    print_usage "--inputs <tp1.nii.gz> <tp2.nii.gz> ... --out-dir <DIR> [options]" \
        "--inputs <FILE> ...          Rigidly realigned time points, in order" \
        "--out-dir <DIR>              Folder for the outputs" \
        "--control-spacing <MM>       Control-point spacing; larger is stiffer" \
        "--regularisation <NUMBER>    Weight of the membrane prior" \
        "--use-skullstrip             Estimate on skull-stripped copies" \
        "--save-displacement          Also write the displacement fields" \
        "--apply                      Also write the warped time points" \
        "--save-template              Also write the subject average" \
        "--verbose                    Print the convergence diagnostics" \
        "--help                       Show the full description and every option" \
        "--version                    Show the version"
}

run_t1prep_module warp_longitudinal "$@"
