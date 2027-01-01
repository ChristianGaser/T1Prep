#!/usr/bin/env bash
# Jacobian modulation of a longitudinal series: runs t1prep.modulate_longitudinal
# with the interpreter T1Prep_utils.sh finds.  The full help is the module's.

set -e

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/T1Prep_utils.sh
source "${script_dir}/T1Prep_utils.sh"

# The synopsis, on stderr like that of every T1Prep tool (print_usage)
usage() {
    print_usage "--mri-dirs <DIR> ... --names <NAME> ... --out-dir <DIR> [options]" \
        "--mri-dirs <DIR> ...         T1Prep's output folder of each time point" \
        "--long-dirs <DIR> ...        Where warp_longitudinal.sh wrote its fields" \
        "--names <NAME> ...           Basename of each time point" \
        "--out-dir <DIR>              Folder for the outputs" \
        "--model <NAME>               ageing (default) or plasticity" \
        "--modulation <NAME>          full (default) or nonlinear" \
        "--tissue-class <NAME>        GM (default), WM or CSF" \
        "--tissue, --displacement, --log-jacobian, --deformation <FILE> ..." \
        "                             The files themselves, instead of --mri-dirs" \
        "--verbose                    Print the volumes of each time point" \
        "--help                       Show the full description and every option" \
        "--version                    Show the version"
}

run_t1prep_module modulate_longitudinal "$@"
