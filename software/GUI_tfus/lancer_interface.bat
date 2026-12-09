@echo off
rem Double-clic : ouvre la console de securite tFUS (Python), MBN inclus (Python seul).
cd /d "%~dp0"
set PY=py
where py >nul 2>nul || set PY=python
%PY% -c "import sys; sys.exit(sys.version_info < (3, 9))" 2>nul || (
    echo Python 3.9 ou plus est requis : https://www.python.org/downloads/
    pause & exit /b 1
)
%PY% -c "import PySide6, pyqtgraph, numpy, serial, scipy, h5py, numba, skimage" 2>nul || (
    echo Librairies manquantes, installation...
    %PY% -m pip install -r python\requirements.txt || (pause & exit /b 1)
)
start "" %PY%w open_interface.py
