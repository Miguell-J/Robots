#include <mujoco/mujoco.h>
#include <stdio.h>
int main(int argc, char **argv) {
  printf("MuJoCo C %s, no integration\n", mj_versionString());
  for (int k = 1; k < argc; k++) {
    char error[2048] = {0};
    mjModel *m = mj_loadXML(argv[k], NULL, error, sizeof(error));
    if (!m) {
      puts(error);
      return 1;
    }
    mjData *d = mj_makeData(m);
    mj_forward(m, d);
    printf("%s nq=%d nv=%d geoms=%d mass=%.10f contacts=%d\n",
           k == 1 ? "direct" : "floating", m->nq, m->nv, m->ngeom,
           mj_getTotalmass(m), d->ncon);
    int b = mj_name2id(m, mjOBJ_BODY, "pelvis");
    if (b >= 0)
      printf("pelvis %.8f kg z=%.8f, subtree COM (%.9f %.9f %.9f)\n",
             m->body_mass[b], d->xpos[3 * b + 2], d->subtree_com[3 * b],
             d->subtree_com[3 * b + 1], d->subtree_com[3 * b + 2]);
    if (k == 2 &&
        (m->nq != 31 || m->nv != 30 || m->ngeom != 112 ||
         mj_getTotalmass(m) < 84.8899 || mj_getTotalmass(m) > 84.8901))
      return 2;
    mj_deleteData(d);
    mj_deleteModel(m);
  }
}
