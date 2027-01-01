"""t1prep.gui

The graphical tools of T1Prep.

* The viewers, Qt and VTK: ``cat_surf_view`` (``CAT_SurfView``) and
  ``cat_vol_view`` (``CAT_VolView``).  Beside the windows, ``surf_options``
  holds the command line, ``surf_files`` which file belongs to which,
  ``surf_data`` reading and computing on surfaces and ``surf_dialogs`` the
  cluster table and the histogram of the first; ``vol_data`` the reading and
  ``montage`` the sheet of slices of the second.  Both use ``controls``,
  ``colormaps``, ``viewer_common`` and ``vtk_widget``.
* The launcher, Qt only: ``launcher`` (``t1prep-gui``) runs the pipeline and
  shows its results.  It starts the viewers as processes of their own and
  imports no VTK itself.
"""

__all__ = [
    "cat_surf_view",
]
