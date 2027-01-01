#!/usr/bin/env bash
# Rigid realignment of a longitudinal series: runs t1prep.realign_longitudinal
# with the interpreter T1Prep_utils.sh finds.  The full help is the module's.

set -e

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/T1Prep_utils.sh
source "${script_dir}/T1Prep_utils.sh"

# The synopsis, on stderr like that of every T1Prep tool (print_usage)
usage() {
    print_usage "--inputs <tp1.nii.gz> <tp2.nii.gz> ... --out-dir <DIR> [options]" \
        "--inputs <FILE> ...          Time points of one subject" \
        "--out-dir <DIR>              Folder for the outputs" \
        "--sample-strategy <NAME>     grid (default) or gradient" \
        "--save-resampled             Also write the realigned volumes" \
        "--update-headers             Only write the new affines into the headers" \
        "--inverse-consistent         Centre the rigid transforms on their mean" \
        "--use-skullstrip             Estimate on skull-stripped copies" \
        "--verbose                    Print the optimiser's diagnostics" \
        "--help                       Show the full description and every option" \
        "--version                    Show the version"
}

run_t1prep_module realign_longitudinal "$@"
