"""Collect Tcl/Tk drag-and-drop extension resources for PyInstaller."""
from PyInstaller.utils.hooks import collect_data_files

datas = collect_data_files("tkinterdnd2")
