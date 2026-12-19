#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS="${OMP_NUM_THREADS:-8}"
TMPDIR="$(mktemp -d)"
export TMPDIR
trap 'rm -rf -- "$TMPDIR"' EXIT
mkdir -p renders checks
python src/package.py
python src/locomotion.py
python src/gltf.py >checks/glb.log
python src/web.py
node src/test_viewer.cjs >checks/webgl.log
(cd "$TMPDIR" && glslangValidator -l rb08-orbita.vert rb08-orbita.frag) >>checks/webgl.log
if [[ "${CHECKS:-1}" == "1" ]]; then
 python src/motion.py
 "${VTK_PYTHON:-/usr/bin/python3}" src/contacts.py .
 python src/check.py
 python src/statics.py >checks/statics.log
 python src/support.py
 MJ="${MJ:-$(python -c 'import mujoco, pathlib; print(pathlib.Path(mujoco.__file__).parent)')}"
 if [[ -f "$MJ/libmujoco.so.3.3.0" ]]; then
  gcc -I"$MJ/include" src/read.c "$MJ/libmujoco.so.3.3.0" -Wl,-rpath,"$MJ" -o "$TMPDIR/read"
  "$TMPDIR/read" rb-008_walk.urdf rb-008_mujoco.urdf >checks/import.log
  if "$TMPDIR/read" rb-008.urdf >checks/full.log; then
   echo "URDF completo importado"
  else
   grep -q mjMINVAL checks/full.log || exit 1
   echo "URDF completo com elos virtuais sem massa. Veja checks/full.log"
  fi
  python src/compare.py
 else
  echo "MuJoCo C 3.3.0 indisponível. Importação não verificada." | tee checks/import.log checks/full.log
 fi
fi
if [[ "${RENDER:-0}" == "1" ]]; then
 export STUDIO="$TMPDIR/studio"
 g++ -std=c++17 -O3 -fopenmp src/studio.cpp -lembree4 -o "$STUDIO"
 python src/render.py 10
fi
