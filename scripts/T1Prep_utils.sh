#!/usr/bin/env bash
#
# PURPOSE: Move utility functions from T1Prep for better code structure
#
# FUNCTIONS (in the order they are defined):
# - indent02, indent04: Indent piped text by two or four spaces.
# - print_usage: The synopsis every tool prints when called without an argument.
# - print_version: The answer to --version.
# - exit_if_empty: Checks if a command line argument is empty and exits with an error message if it is.
# - check_files: Checks if the input files exist.
# - get_no_processes: Number of parallel jobs the available memory allows.
# - cleanup: Stops the progress bar and the background jobs on Ctrl+C.
# - filter_arguments: Filter arguments so that filenames are removed
# - check_python_cmd: Finds and validates the Python interpreter (3.9-3.14).
# - activate_t1prep_env: Interpreter, PYTHONPATH and venv for the wrapper scripts.
# - check_python_module: Checks for python modules.
# - logo: The start-up banner (T1Prep or PyCAT), with the pixel cat beside it.
# - get_pattern: Get the pattern from the desired column in namefile
# - substitute_pattern: Substitute variables in the pattern
# - check_venv_prerequisites: Whether the interpreter can create a venv.
# - check_python_libraries: Checks for python libraries.
# - merge_surface_report: Folds the surface measures of both hemispheres into the report.
# - has_python_libraries: Whether the interpreter has the libraries of requirements.txt.
# - repair_venv: Re-links a venv whose interpreter has moved.
# - install_python_libraries: Installs requirements.txt and T1Prep into the venv.
# - t1prep_output_folder_from_input, get_output_folder: Where the results of an input go.
# - already_processed: Whether the results of an input exist (--no-overwrite).
# - telemetry_allowed, send_sentry: Opt-out check and the anonymous run statistics.
#
# ______________________________________________________________________
#
# Christian Gaser
# Structural Brain Mapping Group (https://neuro-jena.github.io)
# Departments of Neurology and Psychiatry
# Jena University Hospital
# ______________________________________________________________________

# defaults
os_type=$(uname -s) # Determine OS type

# Directory of this T1Prep_utils.sh file (robust when sourced)
script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ----------------------------------------------------------------------
# Dual-mode path resolution
# ----------------------------------------------------------------------
# T1Prep_utils.sh works in two layouts:
#
#   1. Source-tree mode  — repo checkout; this script lives in <repo>/scripts/
#      and the package sits at <repo>/src/t1prep/.  A project-managed venv is
#      expected at <repo>/env/.
#
#   2. Installed mode    — `pip install T1Prep` placed this script in
#      <venv>/bin/ via setuptools `script-files`.  The package sits inside
#      site-packages; locate its data dir via importlib.resources using the
#      venv's python (sibling of this script).  The venv is already active
#      (or at least on PATH), so the venv-management functions are no-ops.
# ----------------------------------------------------------------------

if [ -d "${script_dir}/../src/t1prep" ]; then
  T1PREP_INSTALLED=0
  root_dir="$(cd "${script_dir}/.." && pwd)"
  src_dir=${root_dir}/src/t1prep
  data_dir=${src_dir}/data
  T1prep_env=${root_dir}/env
else
  T1PREP_INSTALLED=1

  # ------------------------------------------------------------------
  # Locate the interpreter that actually has T1Prep installed.
  #
  # This file is *sourced* before parse_args() runs, so an explicit
  # "--python <cmd>" / "--python=<cmd>" on the command line (or the
  # T1PREP_PYTHON env var) is picked up here directly — otherwise the
  # package-data lookup below would ignore --python and fail whenever the
  # default interpreter on PATH is not the one T1Prep was installed into
  # (a common situation with "pip install --user" plus several coexisting
  # Python versions).
  # ------------------------------------------------------------------

  # Pre-scan the original arguments for an explicit interpreter.
  _cli_python=""
  _expect_python=0
  for _arg in "$@"; do
    if [ "${_expect_python}" -eq 1 ]; then
      _cli_python="${_arg}"
      _expect_python=0
      continue
    fi
    case "${_arg}" in
      --python)   _expect_python=1 ;;
      --python=*) _cli_python="${_arg#--python=}" ;;
    esac
  done

  # Try candidate interpreters in priority order and keep the first one that
  # can import the installed t1prep package and resolve its bundled data dir:
  #   1. explicit --python          4. venv sibling next to this script
  #   2. $T1PREP_PYTHON             5. newest versioned python3.14..3.10
  #   3. inherited $python          6. generic python3 / python, then python3.9
  _env_python="${python:-}"
  python=""
  data_dir=""
  _broken_python=""
  for _cand in \
      "${_cli_python}" \
      "${T1PREP_PYTHON:-}" \
      "${_env_python}" \
      "${script_dir}/python" \
      "${script_dir}/python3" \
      "$(command -v python3.14 2>/dev/null || true)" \
      "$(command -v python3.13 2>/dev/null || true)" \
      "$(command -v python3.12 2>/dev/null || true)" \
      "$(command -v python3.11 2>/dev/null || true)" \
      "$(command -v python3.10 2>/dev/null || true)" \
      "$(command -v python3 2>/dev/null || true)" \
      "$(command -v python 2>/dev/null || true)" \
      "$(command -v python3.9 2>/dev/null || true)"; do
    [ -n "${_cand}" ] || continue
    command -v "${_cand}" >/dev/null 2>&1 || [ -x "${_cand}" ] || continue
    # utils and cat_surf are imported by name: "import t1prep" alone no
    # longer loads them (the package imports its parts on first use), and an
    # interpreter whose torch or cat_surf is missing or broken must not win.
    _dd="$("${_cand}" -c 'import t1prep.utils, t1prep.cat_surf; from importlib.resources import files; print(files("t1prep").joinpath("data"))' 2>/dev/null)"
    if [ -n "${_dd}" ] && [ -d "${_dd}" ]; then
      python="${_cand}"
      data_dir="${_dd}"
      break
    fi
    # The probe failed.  Remember the first interpreter that *has* t1prep
    # installed but still cannot import it: that is a broken installation
    # (typically a compiled extension linked against an outdated library),
    # not a missing one, and needs a completely different hint.  find_spec
    # only locates the package, it does not execute it, so it still answers
    # for an installation whose import raises.
    if [ -z "${_broken_python}" ] &&
       "${_cand}" -c 'import importlib.util, sys; sys.exit(0 if importlib.util.find_spec("t1prep") else 1)' >/dev/null 2>&1; then
      _broken_python="${_cand}"
    fi
  done

  if [ -z "${data_dir}" ] || [ ! -d "${data_dir}" ]; then
    # Installed but unimportable: show the real traceback instead of blaming
    # the interpreter choice, which sends users chasing the wrong problem.
    if [ -n "${_broken_python}" ]; then
      echo "ERROR: the t1prep package is installed but cannot be imported." >&2
      echo "Interpreter: ${_broken_python}" >&2
      echo "" >&2
      echo "--- original import error ---" >&2
      "${_broken_python}" -c 'import t1prep.utils, t1prep.cat_surf; from importlib.resources import files; print(files("t1prep").joinpath("data"))' >/dev/null || true
      echo "-----------------------------" >&2
      echo "" >&2
      echo "This is a broken or half-upgraded installation, not the wrong" >&2
      echo "interpreter.  Common causes:" >&2
      echo "  * 'symbol not found in flat namespace' — a compiled extension" >&2
      echo "    (e.g. cat_surf) was linked against an outdated C library;" >&2
      echo "    rebuild that library and reinstall the package." >&2
      echo "  * ModuleNotFoundError — a dependency is missing; reinstall with:" >&2
      echo "        ${_broken_python} -m pip install --force-reinstall T1Prep" >&2
      exit 1
    fi
    echo "ERROR: cannot locate the t1prep package data." >&2
    echo "T1Prep must run with the Python interpreter it was installed into" >&2
    echo "(supported: Python 3.9-3.14)." >&2
    if [ -n "${_cli_python}${T1PREP_PYTHON:-}" ]; then
      echo "The interpreter you selected does not have T1Prep installed." >&2
    fi
    echo "Fix by one of:" >&2
    echo "  * install T1Prep into the interpreter you want to use:" >&2
    echo "        <python> -m pip install T1Prep" >&2
    echo "  * or point T1Prep at the interpreter that already has it:" >&2
    echo "        T1Prep --python /path/to/python ...   (or: export T1PREP_PYTHON=/path/to/python)" >&2
    exit 1
  fi

  # Warn (do not abort) if the resolved interpreter is outside the supported
  # range — the package imported, but behaviour is only verified on 3.9-3.14.
  _pyver="$("${python}" -c 'import sys; print("%d.%d" % sys.version_info[:2])' 2>/dev/null || true)"
  case "${_pyver}" in
    3.9|3.10|3.11|3.12|3.13|3.14) ;;
    *) echo "WARNING: T1Prep is running under Python ${_pyver:-unknown}; only 3.9-3.14 are supported." >&2 ;;
  esac

  src_dir="$(dirname "${data_dir}")"   # site-packages/t1prep
  root_dir="${src_dir}"                # used only by a few legacy code paths
  T1prep_env=""                        # already inside a managed venv
fi

name_file=${data_dir}/Names.tsv

# The templates and atlases are not in data_dir: t1prep.templates downloads
# them.  A name until template_folder has turned it into a path, since a tool
# that only prints its help must not start a download.
surf_templates_dir=templates_surfaces_32k
atlas_templates_dir=atlases_surfaces_32k

# ----------------------------------------------------------------------
# Path of a template or atlas folder, downloaded first when it is missing
# ----------------------------------------------------------------------
# Usage: dir=$(template_folder templates_surfaces_32k) || exit 1
# The progress and any error go to stderr.  The lookup needs no more than the
# standard library, the download also requests.
template_folder()
{
  local _py="${python:-${T1PREP_PYTHON:-}}"
  if [ -z "${_py}" ]; then
     if [ "${T1PREP_INSTALLED:-0}" -ne 1 ] && [ -x "${T1prep_env}/bin/python" ]; then
       _py="${T1prep_env}/bin/python"
     else
       _py=python3
     fi
  fi
  if [ "${T1PREP_INSTALLED:-0}" -ne 1 ]; then
    PYTHONPATH="${root_dir}/src${PYTHONPATH:+:${PYTHONPATH}}" \
      "${_py}" -m t1prep.templates --folder "$1"
  else
    "${_py}" -m t1prep.templates --folder "$1"
  fi
}

# Read T1Prep version from the Python package's __init__.py — the single
# source of truth (pyproject.toml already derives its version from
# t1prep.__version__ via setuptools attr).  Bump __version__ there and
# every shell consumer of T1PREP_VERSION picks it up automatically.
T1PREP_VERSION="$(awk -F'"' '/^__version__[[:space:]]*=/ {print $2; exit}' "${src_dir}/__init__.py" 2>/dev/null)"
T1PREP_VERSION=${T1PREP_VERSION:-unknown}
export T1PREP_VERSION

# Text formatting and colors with fallback
if [ -t 1 ] && [ -n "$TERM" ] && command -v tput >/dev/null 2>&1; then
  # tput available
  BOLD=$(tput bold)
  UNDERLINE=$(tput smul)
  NC=$(tput sgr0)

  BLACK=$(tput setaf 0)
  RED=$(tput setaf 1)
  GREEN=$(tput setaf 2)
  YELLOW=$(tput setaf 3)
  BLUE=$(tput setaf 4)
  PINK=$(tput setaf 5)
  CYAN=$(tput setaf 6)
  WHITE=$(tput setaf 7)
  GRAY=$(tput setaf 8)
  MAGENTA=$(tput setaf 13)
fi

progress_pid= # This will hold the PID of the progress bar monitor
pids=()

# indent, x spaces
function indent02() { sed 's/^/  /'; }
function indent04() { sed 's/^/    /'; }

# ----------------------------------------------------------------------
# Unified command-line behaviour
# ----------------------------------------------------------------------
# Every T1Prep tool answers the same way, with CAT_VolView as the template:
#
#   * called without an argument it prints the synopsis -- the overview of the
#     possible options -- and exits non-zero,
#   * --help prints the full description,
#   * only the "--" spelling of an option is advertised.
#
# Single-dash spellings the tools used before stay valid so existing command
# lines keep working; they are simply no longer listed.
#
# Usage:
#   print_usage "<argument part of the command line>" "<option line>" ...
#
# e.g.
#   print_usage "[options] <filename(s)>" \
#     "--fwhm <FLOAT>    Smoothing kernel FWHM in mm"
#
# The synopsis goes to stderr, as it does in the Python tools, because it is
# printed in place of the work the user asked for.
# ----------------------------------------------------------------------

print_usage() {
  local synopsis prog
  synopsis="$1"
  shift
  prog="$(basename -- "$0")"

  # The colours are only set on a terminal; ":-" keeps a script that runs
  # with "set -u" (process_longitudinal.sh) from stopping here
  {
    echo "${BOLD:-}USAGE:${NC:-}"
    echo "  ${GREEN:-}${prog} ${synopsis}${NC:-}"
    if [ $# -gt 0 ]; then
      echo ""
      echo "${BOLD:-}OPTIONS:${NC:-}"
      local line
      for line in "$@"; do
        # A blank entry separates groups, and a blank line carries no indent
        if [ -z "${line}" ]; then
          echo ""
        else
          echo "  ${line}"
        fi
      done
    fi
    echo ""
    echo "Run '${GREEN:-}${prog} --help${NC:-}' for the full description."
  } >&2
}

# ----------------------------------------------------------------------
# print the version, the answer to --version
# ----------------------------------------------------------------------

print_version() {
  echo "$(basename -- "$0") ${T1PREP_VERSION}"
}

# ----------------------------------------------------------------------
# check arguments
# ----------------------------------------------------------------------

exit_if_empty()
{
  local desc val

  desc="$1"
  shift
  val="$*"

  if [ -z "${val}" ]; then
    echo "${RED}ERROR: No argument given with \"$desc\" command line argument!${NC}" >&2
    exit 1
  fi
}

# ----------------------------------------------------------------------
# check files
# ----------------------------------------------------------------------

check_files()
{
  SIZE_OF_ARRAY="${1}"
  if [ "$SIZE_OF_ARRAY" -eq 0 ]; then
    echo "${RED}ERROR: No files given!${NC}" >&2
    help
    exit 1
  fi

  i=0
  while [ "$i" -lt "$SIZE_OF_ARRAY" ]; do
    if [[ ! "${ARRAY[$i]}" =~ \.nii(\.gz)?$ ]]; then
      echo "${RED}ERROR: File ${ARRAY[$i]} is not a valid NIfTI file${NC}" >&2
      help
      exit 1
    fi
    ((i++))
  done

}

# ----------------------------------------------------------------------
# get # of processes w.r.t. available memory
# ----------------------------------------------------------------------

get_no_processes () {

  ARCH=`uname`
  MEM_LIMIT=$1
  # Guard: ensure MEM_LIMIT is a positive integer to avoid division by zero
  if ! [[ "$MEM_LIMIT" =~ ^[0-9]+$ ]]; then
    MEM_LIMIT=12
  fi
  if [ "$MEM_LIMIT" -le 0 ]; then
    MEM_LIMIT=12
  fi
  
  if [ "$ARCH" == "Linux" ]; then
    # Get total installed memory in MB
    mem_total=$(grep MemTotal /proc/meminfo | awk '{print $2}')

    # Convert KB to GB
    mem_gb=$(echo "scale=2; $mem_total / 1024 / 1024" | bc)

  elif [ "$ARCH" == "Darwin" ]; then
    # Get total installed memory in bytes
    mem_total=$(sysctl hw.memsize | awk '{print $2}')

    # Convert bytes to GB
    mem_gb=$(echo "scale=2; $mem_total / 1024 / 1024 / 1024" | bc)

  elif [ "$ARCH" == "CYGWIN_NT" ] || [ "$ARCH" == "MSYS_NT" ] || [ "$ARCH" == "MINGW32_NT" ] || [ "$ARCH" == "MINGW64_NT" ]; then
    # Get total installed memory in KB
    mem_total=$(wmic ComputerSystem get TotalPhysicalMemory | grep -Eo '[0-9]+')

    # Convert bytes to GB
    mem_gb=$(echo "$mem_total / 1024 / 1024 / 1024" | bc)
  else
    echo "${RED}System $ARCH not recognized${NC}"
    exit 1
  fi
    
  # Calculate number of processes (at least 1) w.r.t. to defined memory limit for each process
  # Use bc for robust division and guard against any unexpected zero values
  if [ "$MEM_LIMIT" -le 0 ]; then
    NUM_JOBS=1
  else
    NUM_JOBS=$(echo "$mem_gb / $MEM_LIMIT" | bc)
  fi
  if [ "$NUM_JOBS" -lt 1 ]; then
    NUM_JOBS=1
  fi
}


# ----------------------------------------------------------------------
# Cleanup function
# ----------------------------------------------------------------------

cleanup() {
  echo " Caught interrupt. Cleaning up..."
  echo ""
  echo "Please note that only new processes can be killed, but already started child processes hast to be maybe manually interrupted."
  if [ -n "$progress_pid" ]; then
    kill "$progress_pid" 2>/dev/null
  fi

  # Kill all background jobs started with nohup
  for pid in "${pids[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null
      wait "$pid" 2>/dev/null
    fi
  done

  wait $progress_pid
  rm -rf "$PROGRESS_DIR"
  exit 1
}

# ----------------------------------------------------------------------
# filter arguments so that filenames are removed; the result is returned in
# the array FILTERED_ARGS
# ----------------------------------------------------------------------

filter_arguments() {
  local args=("$@")   # All input arguments to filter
  local filtered=()   # Array to store filtered arguments
  local filepatterns=("${ARRAY[@]}")  # File patterns to exclude

  for arg in "${args[@]}"; do
    # Check if the argument is a file pattern by comparing it to ${ARRAY[@]}
    local is_filepattern=0
    for pattern in "${filepatterns[@]}"; do
      if [[ "$arg" == "$pattern" ]]; then
        is_filepattern=1
        break
      fi
    done
    if [[ $is_filepattern -eq 0 ]]; then
      filtered+=("$arg")
    fi
  done

  # An array, not echo: the caller's $(...) would split arguments that hold
  # spaces or quotes, e.g. --atlas "'neuromorphometrics', 'suit'"
  # shellcheck disable=SC2034  # read by the caller
  FILTERED_ARGS=(${filtered[@]+"${filtered[@]}"})
}

# ----------------------------------------------------------------------
# Check for python version
# ----------------------------------------------------------------------

check_python_cmd()
{
  # In installed mode the dual-mode block above has already set ``python`` to
  # the venv's interpreter — nothing to discover or validate.
  if [ "${T1PREP_INSTALLED:-0}" -eq 1 ]; then
    return 0
  fi

  if [ -z "$python" ]; then
    # Prefer the newest supported interpreter; python3.9 is only a fallback
    # (it works but is slower on macOS — see requirements.txt torch pin).
    # python3.13/3.14 are not picked by name: that is often a bundled
    # interpreter without T1Prep's dependencies (FSL ships fsl/bin/python3.14).
    # They are accepted via --python, $T1PREP_PYTHON or as the generic python3.
    if command -v python3.12 &>/dev/null; then
      python="python3.12"
    elif command -v python3.11 &>/dev/null; then
      python="python3.11"
    elif command -v python3.10 &>/dev/null; then
      python="python3.10"
    elif command -v python3 &>/dev/null; then
      python="python3"
    elif command -v python &>/dev/null; then
      python="python"
    elif command -v python3.9 &>/dev/null; then
      python="python3.9"
    else
      echo "${RED}Correct python version 3.9-3.14 was not found. Please use '--python' flag to define Python command and/or install Python${NC}" 2>&1
      exit 1
    fi
  fi

  # 3.9-3.14 are tested; newer versions are allowed (requires-python has no
  # upper bound) but get a warning, older ones are refused.
  python_version=$($python -V 2>&1)
  if echo "$python_version" | grep -qE '^Python 3\.(9|1[0-4])\.'; then
    :
  elif echo "$python_version" | grep -qE '^Python 3\.(1[5-9]|[2-9][0-9])\.'; then
    echo "${YELLOW}WARNING: ${python_version} is newer than the tested Python 3.9-3.14.${NC}" >&2
  else
    echo "${RED}Only Python version 3.9 or newer is supported. Please use '--python' flag to define Python command and/or install Python${NC}" 2>&1
    exit 1
  fi
}

# ----------------------------------------------------------------------
# Make the t1prep package importable for a "${python} -m t1prep.<module>" call
# ----------------------------------------------------------------------
# Installed mode: pip put the calling script in <venv>/bin next to the
# interpreter that actually has t1prep, and the dual-mode block at the top of
# this file already pointed ``python`` at it -- there is nothing to activate.
#
# Source-tree mode:
#   * ${root_dir}/src is prepended to PYTHONPATH unconditionally.  PYTHONPATH
#     is searched before site-packages, so the checkout wins over a
#     pip-installed (possibly older) t1prep -- otherwise running a wrapper
#     from a source tree can silently execute stale code from site-packages.
#   * an explicit --python / $T1PREP_PYTHON is used as given, whether or not
#     there is a venv, and is never replaced by the search below.
#   * otherwise the project-managed venv at ${T1prep_env} is activated when it
#     exists.  A missing venv is *not* fatal: unlike the full T1Prep pipeline
#     these wrappers only need the Python dependencies, so any interpreter
#     providing them works -- including a system Python that T1Prep was pip
#     installed into.
#   * without a venv, the interpreter check_python_cmd picked by name is kept
#     only if it has those dependencies; otherwise the first one that has
#     them is used, in the order of the installed-mode search.  On a GitHub
#     runner the system python3.12 comes ahead of the python3 that T1Prep was
#     installed into.
#
# Callers that parse --python themselves set ``python_explicit`` before
# calling, exactly as scripts/dice.sh does.
# ----------------------------------------------------------------------

activate_t1prep_env()
{
  python="${python:-${T1PREP_PYTHON:-}}"
  local _cand
  check_python_cmd

  [ "${T1PREP_INSTALLED:-0}" -eq 1 ] && return 0

  export PYTHONPATH="${root_dir}/src${PYTHONPATH:+:${PYTHONPATH}}"

  [ -n "${python_explicit:-}${T1PREP_PYTHON:-}" ] && return 0

  if [ -f "${T1prep_env}/bin/activate" ]; then
    # shellcheck disable=SC1091
    source "${T1prep_env}/bin/activate"
    python="${T1prep_env}/bin/python"
  elif ! "${python}" -c 'import cat_surf' >/dev/null 2>&1; then
    # cat_surf is the first dependency t1prep/__init__.py imports; importing
    # t1prep itself would add seconds (torch) to every call.  If no candidate
    # has it, the pick stays so the module call reports the import error.
    for _cand in python3.14 python3.13 python3.12 python3.11 python3.10 \
                 python3 python python3.9; do
      [ "${_cand}" != "${python}" ] || continue
      command -v "${_cand}" >/dev/null 2>&1 || continue
      if "${_cand}" -c 'import cat_surf' >/dev/null 2>&1; then
        python="${_cand}"
        break
      fi
    done
  fi

  return 0
}

# ----------------------------------------------------------------------
# Check for python modules (e.g. pip)
# ----------------------------------------------------------------------
# Only for modules that run as "python -m <module> --help" (venv and pip):
# that is how the installer calls them.  "python -c 'import pip'" is no test
# for pip.  With SETUPTOOLS_USE_DISTUTILS=local the setuptools 58.1.0 of a
# Python 3.9 venv hooks that import and looks for __file__ in every caller,
# which "-c" does not have, so a pip that works was reported as missing.
# importlib.util.find_spec runs into the same hook.

check_python_module() {
    # They are needed to build env/, which an installed T1Prep never does; its
    # environment may well have no pip (uv venv, python -m venv --without-pip)
    if [ "${T1PREP_INSTALLED:-0}" -eq 1 ]; then
        return 0
    fi

    if ! ${python} -m "$1" --help >/dev/null 2>&1; then
        echo "Error: Python module '$1' is not installed."
        echo "On Linux use 'apt install $(basename "$python")-"$1"'"
        exit 1
    fi
}

# ----------------------------------------------------------------------
# Logo
# ----------------------------------------------------------------------

# The PyCAT cat (src/t1prep/data/CAT_logo.svg) as pixel art, one character
# per pixel, two pixels per character cell (see _logo_render_cat), so the
# number of rows must stay even and all rows equally long.  Colours are in
# _logo_pixel_color.
_LOGO_CAT_PIXELS=(
'......o........o.........'
'.....oho......oho........'
'....oh#ho....oh#ho.......'
'....oheko....oheko.......'
'...oh#eehoooohee#ho......'
'...oh#ee#hhhh#ee#ko......'
'..oh##############ho.....'
'..oh##############ko.....'
'.oh################ko....'
'.oh#####Y####Y#####ko....'
'.oh####YPW##YPW####ko....'
'.oh####YPY##YPY####ko....'
'oh#####YPY##YPY#####ho...'
'oh######y####y######ko...'
'oh########nn########ko...'
'.oh#################ho...'
'.oh##################ho..'
'.oh#################c#ho.'
'.oh####k######k#####cc#ho'
'.oh####k######k#####cc#ho'
'..ohk##k######k####cc#ho.'
'...oohkkkkkkkkk##cc##ho..'
'.....oooooooooo####hoo...'
'...............ooooo.....'
)

# 256-colour index of one pixel character in _logo_px (empty: transparent).
# A global instead of $(...), which would fork once per pixel.
_logo_pixel_color() {
    case "$1" in
        o)   _logo_px= ;;      # outline, opaque
        h)   _logo_px=238 ;;   # fur, rim light
        '#') _logo_px=235 ;;   # fur
        k)   _logo_px=233 ;;   # fur, shade and the lines between the legs
        c)   _logo_px=232 ;;   # crease between body and tail
        e)   _logo_px=95 ;;    # inner ears
        Y)   _logo_px=220 ;;   # eyes
        y)   _logo_px=178 ;;   # eyes, lower rim
        P)   _logo_px=16 ;;    # pupils
        W)   _logo_px=231 ;;   # glints
        n)   _logo_px=137 ;;   # nose
        *)   _logo_px= ;;
    esac
}

# Render _LOGO_CAT_PIXELS into _LOGO_CAT_LINES, one string per terminal row.
# Every cell resets its colours, so the lines can be printed next to text.
#
# The upper pixel of a cell is its background colour and the lower one a ▄
# in the foreground colour; neither █ nor ▀ is used.  A background fills the
# whole cell, but terminals that draw block glyphs from the font (Terminal.app)
# leave the part of the line the glyph does not reach empty: Menlo's █ and ▀
# end 14 % of the line below its top, which striped every row of the cat,
# while its ▄ reaches down past the bottom of the cell.  A cell whose lower
# pixel is transparent therefore draws the ▄ in the terminal's own background
# colour, by reverse video.
_logo_render_cat() {
    local esc=$'\033' r c up lo top bot line
    _LOGO_CAT_LINES=()
    for ((r = 0; r < ${#_LOGO_CAT_PIXELS[@]}; r += 2)); do
        up=${_LOGO_CAT_PIXELS[r]}
        lo=${_LOGO_CAT_PIXELS[r + 1]:-}
        line=
        for ((c = 0; c < ${#up}; c++)); do
            _logo_pixel_color "${up:c:1}"; top=$_logo_px
            _logo_pixel_color "${lo:c:1}"; bot=$_logo_px
            if [ "$top" = "$bot" ]; then
                if [ -z "$top" ]; then
                    line+=' '
                else
                    line+="${esc}[48;5;${top}m ${esc}[49m"
                fi
            elif [ -z "$bot" ]; then
                line+="${esc}[7;38;5;${top}m▄${esc}[27;39m"
            elif [ -z "$top" ]; then
                line+="${esc}[38;5;${bot}m▄${esc}[39m"
            else
                line+="${esc}[48;5;${top};38;5;${bot}m▄${esc}[39;49m"
            fi
        done
        _LOGO_CAT_LINES+=("$line")
    done
}

# Whether to draw the cat: colours on (a terminal, not the log mode of
# parallelize), 256 colours, and at least $1 columns, so nothing wraps.
_logo_cat_ok() {
    local colors cols size
    [ -n "${NC:-}" ] || return 1
    case "${COLORTERM:-}" in
        truecolor|24bit) ;;
        *) colors=$(tput colors 2>/dev/null) || return 1
           [ "${colors:-0}" -ge 256 ] 2>/dev/null || return 1 ;;
    esac
    # The width of the terminal the banner goes to (fd 1, passed in as fd 3):
    # inside $(...) a plain tput or stty sees the pipe instead, and tput then
    # answers terminfo's 80 whatever the window.
    { size=$(stty size <&3 2>/dev/null); } 3>&1
    cols=${size#* }
    [ -n "$cols" ] || cols=${COLUMNS:-80}
    [ "${cols:-0}" -ge "$1" ] 2>/dev/null
}

_LOGO_GAP='   '    # between cat and wordmark

# Print the cat with the multi-line wordmark $1 (text colour $2) beside it, the
# shorter of the two centred vertically on the other.  The IFS split also
# drops empty lines, such as the first one of $art.
_logo_beside_cat() {
    local text=$1 color=$2 wm=() blank i k n_cat n_wm rows cat_off=0 wm_off=0
    IFS=$'\n' read -r -d '' -a wm <<< "$text" || true
    _logo_render_cat
    printf -v blank '%*s' "${#_LOGO_CAT_PIXELS[0]}" ''
    n_cat=${#_LOGO_CAT_LINES[@]}
    n_wm=${#wm[@]}
    if [ "$n_cat" -ge "$n_wm" ]; then
        rows=$n_cat; wm_off=$(( (n_cat - n_wm) / 2 ))
    else
        rows=$n_wm; cat_off=$(( (n_wm - n_cat) / 2 ))
    fi
    printf '\n'
    for ((i = 0; i < rows; i++)); do
        k=$(( i - cat_off ))
        if [ "$k" -ge 0 ] && [ "$k" -lt "$n_cat" ]; then
            printf '%s' "${_LOGO_CAT_LINES[k]}"
        else
            printf '%s' "$blank"
        fi
        k=$(( i - wm_off ))
        if [ "$k" -ge 0 ] && [ "$k" -lt "$n_wm" ]; then
            printf '%s%b%s%b' "$_LOGO_GAP" "$color" "${wm[k]}" "$NC"
        fi
        printf '\n'
    done
}

logo() {
    local TEXT_COLOR="$GRAY"    # colour for every other character
    local art banner_width art_width block_bg

    # The PyCAT symlink (scripts/PyCAT -> T1Prep) runs this very same
    # orchestrator, so only the banner differs: pick it from the name the user
    # actually invoked.  $0 carries that name even though logo() itself lives in
    # this sourced helper.
    if [ "$(basename -- "$0")" = "PyCAT" ]; then
        # Padded out to the banner width below, because this art's last row
        # holds only the descender of the "y".
        block_bg=46    # SGR background of the █ blocks: green
        banner_width=41
        art_width=41
        art='
██████╗          ██████╗ █████╗ ████████╗
██╔══██╗██╗  ██╗██╔════╝██╔══██╗╚══██╔══╝
██████╔╝██║  ██║██║     ███████║   ██║
██╔═══╝ ╚██████║██║     ██╔══██║   ██║
██║      ╚═══██║╚██████╗██║  ██║   ██║
╚═╝      █████╔╝ ╚═════╝╚═╝  ╚═╝   ╚═╝
         ╚════╝
aka T1Prep
'
    else
        block_bg=44    # SGR background of the █ blocks: blue
        banner_width=0
        art_width=46
        art='
████████╗ ██╗ ██████╗ ██████╗ ███████╗██████╗ 
╚══██╔══╝███║ ██╔══██╗██╔══██╗██╔════╝██╔══██╗
   ██║    ██║ ██████╔╝██████╔╝█████╗  ██████╔╝
   ██║    ██║ ██╔═══╝ ██╔══██╗██╔══╝  ██╔═══╝ 
   ██║    ██║ ██║     ██║  ██║███████╗██║     
   ╚═╝    ╚═╝ ╚═╝     ╚═╝  ╚═╝╚══════╝╚═╝   
aka as PyCat
'
    fi

    # trim one trailing newline if present (so last-line extraction works)
    [[ ${art: -1} == $'\n' ]] && art="${art%$'\n'}"

    # split into head (everything up to last newline) and last line
    local last="${art##*$'\n'}"
    local head="${art%"$last"}"
    local version="version ${T1PREP_VERSION}" pad

    # With colours, each █ becomes a space in the background colour, which
    # fills the whole cell; the font's █ leaves a stripe at the top of every
    # row in Terminal.app (see _logo_render_cat).  Runs of blocks share one
    # escape pair.  Without colours (log files) the █ stay.
    local on='' off='' blk='█'
    if [ -n "${NC:-}" ]; then
        on=$'\033['"${block_bg}m"
        off=$'\033[49m'
        blk="${on} ${off}"
    fi

    # With the cat, where the terminal allows it (see _logo_cat_ok), the
    # version stays within the wordmark's width so that both banners fit 80
    # columns: flush right on the last row where there is room (PyCAT), else
    # on a row of its own (T1Prep).  Under a non-UTF-8 locale ${#last} counts
    # bytes, which just moves the version to its own row.
    if _logo_cat_ok "$(( ${#_LOGO_CAT_PIXELS[0]} + ${#_LOGO_GAP} + art_width ))"; then
        if [ $(( ${#last} + 1 + ${#version} )) -le "${art_width}" ]; then
            printf -v pad '%*s' "$(( art_width - ${#last} - ${#version} ))" ''
            last+="${pad}${version}"
        else
            printf -v pad '%*s' "$(( art_width > ${#version} ? art_width - ${#version} : 0 ))" ''
            last+=$'\n'"${pad}${version}"
        fi
        art=${head}${last}
        art=${art//█/${blk}}
        art=${art//"${off}${on}"/}
        _logo_beside_cat "$art" "$TEXT_COLOR"
        return
    fi

    # Wordmark alone (log files, terminals without 256 colours, narrow
    # windows).  Pad the final row out to the banner width so "version ..."
    # stays flush right.  Under a non-UTF-8 locale ${#last} counts bytes rather
    # than glyphs, which just yields no padding instead of a broken banner.
    if [ "${banner_width}" -gt 0 ]; then
        printf -v pad '%*s' "${banner_width}" ''
        last+="${pad:${#last}}"
    fi

    # append version to the last line (stay in TEXT_COLOR)
    last+="${TEXT_COLOR} ${version}"

    # Blocks as above; every other character stays in TEXT_COLOR
    art=${head}${last}
    art=${art//█/${blk}}
    [ -n "$on" ] && art=${art//"${off}${on}"/}

    # print
    printf "%b%s%b\n" "$TEXT_COLOR" "$art" "$NC"
}

# ----------------------------------------------------------------------
# Get the pattern from the desired column in name_file
# ----------------------------------------------------------------------

get_pattern() {
  local code="$1"
  local colnum="$2"
  awk -v c="$code" -v n="$colnum" '$1 == c {print $n}' ${name_file}
}

# ----------------------------------------------------------------------
# Substitute variables in the pattern
# ----------------------------------------------------------------------

substitute_pattern() {
  local pattern="$1"
  local hemi="$2"
  local desc="$3"
  local space="$4"
  local atlas_surf="$5"
  # BIDS names end in a suffix of their own, so the _T1w of the input goes;
  # CAT12 names keep the name of the image.  Mirrors output_bname() in
  # src/t1prep/_names.py.
  local bname_clean="${bname}"
  [ "${use_bids_naming:-0}" -eq 1 ] && bname_clean="${bname%_T1w}"
  pattern="${pattern//\{bname\}/$bname_clean}"
  pattern="${pattern//\{side\}/$hemi}"
  pattern="${pattern//\{space\}/$space}"
  pattern="${pattern//\{desc\}/$desc}"
  pattern="${pattern//\{atlas\}/$atlas_surf}"
  pattern="${pattern//\{nii_ext\}/$nii_ext}"
  pattern="${pattern//\../.}"
  echo $pattern
}

# ----------------------------------------------------------------------
# Verify that the selected Python can create a venv (ensurepip available).
# Prints a precise install hint and exits if not.
# ----------------------------------------------------------------------

check_venv_prerequisites()
{
  if $python -m ensurepip --version &>/dev/null; then
    return 0
  fi

  # Determine the major.minor version for the precise package name
  local py_ver
  py_ver="$($python -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")'  2>/dev/null || echo "")"

  echo "${RED}Python venv/ensurepip is not available for ${python:-python}.${NC}" >&2
  if [ -n "$py_ver" ]; then
    echo "On Debian/Ubuntu run:  sudo apt-get install python${py_ver}-venv" >&2
  else
    echo "On Debian/Ubuntu run:  sudo apt-get install python3-venv" >&2
  fi
  echo "Then re-run the installer." >&2
  exit 1
}

# ----------------------------------------------------------------------
# Check for python libraries
# ----------------------------------------------------------------------

check_python_libraries()
{
  # In installed mode the user already has a managed venv with T1Prep on it
  # (otherwise we wouldn't be running).  Recreating it from here would clobber
  # their environment.  Quietly accept --install / --re-install as no-ops.
  if [ "${T1PREP_INSTALLED:-0}" -eq 1 ]; then
    if [ "${re_install:-0}" -eq 1 ] || [ "${install_only:-0}" -eq 1 ]; then
      echo "${YELLOW}--install/--re-install ignored: T1Prep was installed via pip; reinstall with 'pip install --force-reinstall T1Prep' if needed.${NC}"
    fi
    return 0
  fi

  # Remove T1pre-env if reinstallation is selected
  [[ -d "${T1prep_env}" && "${re_install}" -eq 1 ]] &&  rm -r "${T1prep_env}"

  # Repair broken venv python symlinks (e.g. env synced via Dropbox across systems)
  if [[ -d "${T1prep_env}" ]] && ! "${T1prep_env}/bin/python" -c "pass" &>/dev/null; then
    repair_venv
  fi

  if [ ! -d ${T1prep_env} ]; then
    check_venv_prerequisites
    if ! $python -m venv ${T1prep_env}; then
      echo "${RED}Failed to create Python virtual environment at ${T1prep_env}.${NC}" >&2
      exit 1
    fi
    install_python_libraries
  fi

  if [ ! -f "${T1prep_env}/bin/activate" ]; then
    echo "${RED}Virtual environment at ${T1prep_env} is missing the activate script.${NC}" >&2
    exit 1
  fi

  source ${T1prep_env}/bin/activate
  echo "${YELLOW}source ${T1prep_env}/bin/activate${NC}"
  
  # Check that installation was successful and try it a 2nd time otherwise; this
  # also brings an environment up to date that is older than the checkout
  if ! has_python_libraries; then
    echo "${YELLOW}The Python libraries in ${T1prep_env} are incomplete or older than requirements.txt.${NC}"
    install_python_libraries
  fi
}

# ----------------------------------------------------------------------
# Fold the surface measures of the two hemispheres into the report
# ----------------------------------------------------------------------
# Usage: merge_surface_report <report_dir> <bname>
#
# Each hemisphere writes its measures (glued sulci, thickness distribution,
# barrier reference) to a file of its own, <bname>_glued-lh.json and -rh.json,
# because both run at once and share the report.  t1prep-run merges them once
# both are done; T1Prep did not, so its reports lacked them and the two files
# stayed behind.  Never fatal: the report is complete without the measures.

merge_surface_report()
{
  local -a _py
  read -r -a _py <<< "${python}"
  "${_py[@]}" -c 'import sys
from t1prep.report import merge_surface_measures
merge_surface_measures(sys.argv[1], sys.argv[2])' "$1" "$2" || true
}

# ----------------------------------------------------------------------
# Whether the interpreter has the Python libraries of requirements.txt
# ----------------------------------------------------------------------
# cat_surf stands for them: it is the first dependency t1prep/__init__.py
# imports and nothing but requirements.txt brings it, while importing t1prep
# itself would add seconds (torch) to every call.  Given further modules,
# those have to import as well.
#
# It also has to be as new as requirements.txt asks for: T1Prep calls functions
# of the release it names.  After a "git pull" that raised it, an old
# environment used to pass, and the run then stopped with an AttributeError.
# A cat-surf run from its sources calls itself 0.0.dev0 and is taken as it is.
#
# The check used to be "import deepmriprep".  deepmriprep left the
# requirements in 0.9.0 (T1Prep runs its networks itself, see t1prep.nn), so
# from then on no fresh environment passed it: the installer ended in
# "Installation of deepmriprep not successful" before T1Prep was installed.

has_python_libraries()
{
  local _modules="cat_surf${1:+, $1}" _minimum
  _minimum="$(sed -n 's/^cat-surf>=\([0-9.]*\).*/\1/p' "${root_dir}/requirements.txt" 2>/dev/null)"
  $python -c "import ${_modules}
import re
digits = lambda version: [int(n) for n in re.findall('[0-9]+', version)]
raise SystemExit([0, 0, 0] < digits(cat_surf.__version__)[:3] < digits('${_minimum:-0}'))" &>/dev/null
}

# ----------------------------------------------------------------------
# Repair a broken venv by re-linking python to the current system interpreter.
# If the Python major.minor version changed, recreate the venv instead.
# ----------------------------------------------------------------------

repair_venv()
{
  local real_python
  real_python="$(command -v "$python")"
  if [[ -z "$real_python" ]]; then
    echo "${RED}Cannot find system python '${python}' to repair venv.${NC}" >&2
    return 1
  fi

  # Resolve to absolute path
  real_python="$(cd "$(dirname "$real_python")" && pwd)/$(basename "$real_python")"

  # Determine the version of the system python
  local sys_ver
  sys_ver="$("$real_python" -c 'import sys; print(f"{sys.version_info.major}.{sys.version_info.minor}")')"

  # Determine the version the venv was built with (from pyvenv.cfg)
  local venv_ver
  venv_ver="$(sed -n 's/^version = \([0-9]*\.[0-9]*\).*/\1/p' "${T1prep_env}/pyvenv.cfg" 2>/dev/null || true)"

  if [[ "$sys_ver" != "$venv_ver" ]]; then
    echo "${YELLOW}Python version changed (${venv_ver} -> ${sys_ver}). Recreating environment...${NC}"
    rm -rf "${T1prep_env}"
    return
  fi

  echo "${YELLOW}Repairing environment symlinks for this system...${NC}"
  local bin_dir="${T1prep_env}/bin"
  local real_dir
  real_dir="$(dirname "$real_python")"

  # Fix the versioned symlink (e.g. python3.11 -> system python)
  ln -sf "$real_python" "${bin_dir}/python${sys_ver}"
  # Fix python3 and python -> the versioned symlink
  ln -sf "python${sys_ver}" "${bin_dir}/python3"
  ln -sf "python${sys_ver}" "${bin_dir}/python"

  # Update pyvenv.cfg home to the new interpreter directory
  if [[ -f "${T1prep_env}/pyvenv.cfg" ]]; then
    sed -i.bak "s|^home = .*|home = ${real_dir}|" "${T1prep_env}/pyvenv.cfg"
    rm -f "${T1prep_env}/pyvenv.cfg.bak"
  fi

  # Verify the repair worked
  if ! "${bin_dir}/python" -c "pass" &>/dev/null; then
    echo "${YELLOW}Repair failed. Recreating environment...${NC}"
    rm -rf "${T1prep_env}"
  fi
}

# ----------------------------------------------------------------------
# Install the Python libraries (requirements.txt) and T1Prep itself
# ----------------------------------------------------------------------

install_python_libraries()
{
  echo "Install the Python libraries of T1Prep"
  check_venv_prerequisites
  if ! $python -m venv ${T1prep_env}; then
    echo "${RED}Failed to create Python virtual environment at ${T1prep_env}.${NC}" >&2
    exit 1
  fi
  if [ ! -f "${T1prep_env}/bin/activate" ]; then
    echo "${RED}Virtual environment at ${T1prep_env} is missing the activate script.${NC}" >&2
    exit 1
  fi
  source ${T1prep_env}/bin/activate

  # PYTHONIOENCODING=utf-8: guards against a crash when sys.stdout.encoding is
  # None (no locale set) inside pip's error handler; kept as cheap insurance.
  # --no-compile: skips bytecode compilation during install, avoiding pip crashes
  # on template files (e.g. PySide6's __init__.tmpl.py) that contain Jinja2
  # syntax and are not valid Python.
  PYTHONIOENCODING=utf-8 $python -m pip install -U pip
  PYTHONIOENCODING=utf-8 $python -m pip install --no-compile -r ${root_dir}/requirements.txt

  # torch as well: the largest of them, and the one a platform is most
  # likely to have no wheel for
  if ! has_python_libraries torch; then
    echo "${RED}ERROR: Installation of the Python libraries not successful.
      Please install them manually:
      $python -m pip install -r ${root_dir}/requirements.txt${NC}" >&2
    exit 1
  fi

  # Install the T1Prep package itself so all entry points land in <venv>/bin:
  # the bash 'T1Prep' orchestrator (via setuptools script-files) plus the
  # t1prep-run / t1prep-gui / CAT_SurfView / t1prep-download-models console
  # scripts.  --no-deps because requirements.txt above already installed (and
  # pinned) every dependency.  This makes the environment's bin/ the single
  # directory to put on PATH.
  PYTHONIOENCODING=utf-8 $python -m pip install --no-compile --no-deps "${root_dir}"

  # Allow executable on MacOS
  case "$os_type" in
    Darwin*)  
      # Remove quarantine for all files in folder
      if command -v xattr >/dev/null 2>&1; then
        xattr -dr com.apple.quarantine "$root_dir" 2>/dev/null || true
      else
        echo "xattr not found; skipping quarantine removal."
      fi
      ;;
  esac
}

# ----------------------------------------------------------------------
# Get output folder depending on BIDS structure
# ----------------------------------------------------------------------

t1prep_output_folder_from_input()
{
  # Compute output folder (outdir0), use_subfolder, and bname from an input file.
  # This is the shared logic used by both scripts/T1Prep and scripts/process_longitudinal.sh.
  #
  # Arguments:
  #   $1: input NIfTI file path
  #   $2: override out-dir ("" means: use dataset-root for BIDS, or input folder for non-BIDS)
  #   $3: T1Prep version string (e.g. "0.2.4")
  #   $4: use_amap flag (0/1)
  #
  # Outputs (globals, for backward compatibility with existing scripts):
  #   outdir0, use_subfolder, bname
  local FILE="$1"
  local outdir_override="${2:-}"
  local version_arg="${3:-${T1PREP_VERSION:-}}"
  local use_amap_arg="${4:-0}"

  # Keep folder naming stable: T1Prep-v<version> and avoid accidental "vv".
  version_arg="${version_arg#v}"

  # Normalize outdir override to an absolute path so that later `cd` calls
  # (e.g. in surface estimation) do not break relative paths.
  if [ -n "${outdir_override}" ] && [[ "${outdir_override}" != /* ]]; then
    outdir_override="$(pwd)/${outdir_override}"
  fi

  bname=$(basename "$FILE")
  bname="${bname%.nii.gz}"
  bname="${bname%.nii}"

  local add_str=""
  if [ "${use_amap_arg}" -eq 1 ]; then
    add_str="Amap"
  fi

  local dname
  dname=$(dirname "$FILE")
  dname=$(cd "$dname" && pwd) # absolute directory of input file

  # Detect BIDS structure if parent is 'anat'
  local upper_dname
  upper_dname=$(basename "$dname")
  if [ "${upper_dname}" = "anat" ]; then
    use_subfolder=0
    local sess_folder=""
    local subj_dir=""
    local dataset_root=""

    local sess_folder0
    sess_folder0=$(dirname "$dname")
    local sess_base
    sess_base=$(basename "$sess_folder0")
    if [[ "$sess_base" == ses-* ]]; then
      sess_folder="$sess_base"
      subj_dir=$(dirname "$sess_folder0")
    else
      subj_dir=$(dirname "$dname")
      sess_folder=""
    fi
    local subj_base
    subj_base=$(basename "$subj_dir")
    dataset_root=$(dirname "$subj_dir")

    local base_dir
    if [ -z "${outdir_override}" ]; then
      base_dir="${dataset_root}"
    else
      base_dir="${outdir_override}"
    fi

    if [ -n "$sess_folder" ]; then
      outdir0="${base_dir}/derivatives/T1Prep${add_str}-v${version_arg}/${subj_base}/${sess_folder}/anat"
    else
      outdir0="${base_dir}/derivatives/T1Prep${add_str}-v${version_arg}/${subj_base}/anat"
    fi
  else
    use_subfolder=1
    if [ -z "${outdir_override}" ]; then
      outdir0="${dname}"
    else
      outdir0="${outdir_override}"
    fi
  fi
}

get_output_folder()
{
  local FILE=$1
  t1prep_output_folder_from_input "$FILE" "${outdir:-}" "${T1PREP_VERSION}" "${use_amap}"
}

already_processed()
{
  # Usage: already_processed <outdir0> <bname> <pattern> <use_bids_naming>
  # Succeeds when the subject's results exist (--no-overwrite <pattern>):
  #   CAT12 names: <outdir0>/<pattern><bname>*, e.g. pattern surf/lh.thickness.
  #   BIDS names:  <outdir0>/<bname without _T1w>*<pattern>*, e.g. label-GM_probseg
  # Mirrors _already_processed() in src/t1prep/t1prep.py.
  local outdir0="$1" bname="$2" pattern="$3" bids="${4:-0}"
  local matches
  if [ "${bids}" -eq 1 ]; then
    matches=$(ls -d "${outdir0}/${bname%_T1w}"*"${pattern}"* 2>/dev/null)
  else
    matches=$(ls -d "${outdir0}/${pattern}${bname}"* 2>/dev/null)
  fi
  [ -n "${matches}" ]
}

telemetry_allowed()
{
  # Usage: telemetry_allowed
  # Fails when T1PREP_NO_TRACK or DO_NOT_TRACK is set to anything but
  # 0/false/no/off; mirrors telemetry_enabled() in src/t1prep/_telemetry.py.
  local value
  for value in "${T1PREP_NO_TRACK:-}" "${DO_NOT_TRACK:-}"; do
    case "$(printf '%s' "${value}" | tr '[:upper:]' '[:lower:]')" in
      ""|0|false|no|off) ;;
      *) return 1 ;;
    esac
  done
  return 0
}

_send_sentry_event()
{
  # Usage: _send_sentry_event <host> <project_id> <dsn> <level> <message> <n_success> <n_errors>
  # Sends a single Sentry event envelope (feeds issues-timeseries and release tracking).
  local host="$1" project_id="$2" dsn="$3" level="$4" message="$5"
  local n_success="$6" n_errors="$7"

  local EVENT_ID
  EVENT_ID=$(uuidgen | tr '[:upper:]' '[:lower:]' | tr -d '-')
  local SENT_AT
  SENT_AT=$(date -u +"%Y-%m-%dT%H:%M:%SZ")
  # The "system" tag, e.g. Darwin-arm64 (cpu_arch used to be unset, so empty)
  local cpu_arch
  cpu_arch="${os_type:-$(uname -s)}-$(uname -m)"

  local event
  event=$(printf \
    '{"event_id":"%s","timestamp":"%s","platform":"other","release":"%s","level":"%s","logger":"t1prep","message":"%s","tags":[["version","%s"],["system","%s"]],"extra":{"n_success":%d,"n_errors":%d}}' \
    "${EVENT_ID}" "${SENT_AT}" "${T1PREP_VERSION}" "${level}" "${message}" \
    "${T1PREP_VERSION}" "${cpu_arch}" "${n_success}" "${n_errors}")

  local event_len=${#event}

  printf '{"event_id":"%s","dsn":"%s","sent_at":"%s"}\n{"type":"event","length":%d}\n%s' \
    "${EVENT_ID}" "${dsn}" "${SENT_AT}" "${event_len}" "${event}" \
    | curl -sS -o /dev/null -X POST "https://${host}/api/${project_id}/envelope/" \
        -H "Content-Type: application/x-sentry-envelope" \
        --data-binary @- 2>/dev/null &
}

send_sentry()
{
  # Usage: send_sentry <n_success> <n_errors>
  # Sends Sentry events so they appear in the Sentry issues-timeseries dashboard
  # with per-release/version breakdowns:
  #   info event  – one per invocation (total calls + processed count)
  #   error event – only when n_errors > 0 (feeds "Errors Over Time" widget)
  local n_success="${1:-0}"
  local n_errors="${2:-0}"

  telemetry_allowed || return 0

  local DSN="https://ca6089ed5dc4326c6c69afc3684c5fc1@o4511309449068544.ingest.de.sentry.io/4511309454311504"
  local HOST
  HOST=$(echo "$DSN" | sed -E 's#https://[^@]+@([^/]+)/.*#\1#')
  local PROJECT_ID
  PROJECT_ID=$(echo "$DSN" | sed -E 's#.*/([0-9]+)$#\1#')

  # Always send a summary info event (counts as a "Total Event" in the dashboard)
  _send_sentry_event "${HOST}" "${PROJECT_ID}" "${DSN}" \
    "info" "T1Prep run: ${n_success} succeeded, ${n_errors} failed" \
    "${n_success}" "${n_errors}"

  # Send an error-level event only when there were failures
  if [ "${n_errors}" -gt 0 ]; then
    _send_sentry_event "${HOST}" "${PROJECT_ID}" "${DSN}" \
      "error" "T1Prep: ${n_errors} file(s) failed to process" \
      "${n_success}" "${n_errors}"
  fi
}
