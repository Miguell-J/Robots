#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <embree4/rtcore.h>
#include <vector>
using namespace std;
struct V {
  float x, y, z;
  V operator+(V a) const { return {x + a.x, y + a.y, z + a.z}; }
  V operator-(V a) const { return {x - a.x, y - a.y, z - a.z}; }
  V operator*(float a) const { return {x * a, y * a, z * a}; }
  V operator*(V a) const { return {x * a.x, y * a.y, z * a.z}; }
  float dot(V a) const { return x * a.x + y * a.y + z * a.z; }
  V norm() { return *this * (1.f / sqrtf(dot(*this) + 1.e-16f)); }
  V cross(V a) const {
    return {y * a.z - z * a.y, z * a.x - x * a.z, x * a.y - y * a.x};
  }
};
struct Tri {
  V a, b, c, col;
  float shine, glow;
  V n0, n1, n2;
};
thread_local unsigned seed;
float rnd() {
  seed ^= seed << 13;
  seed ^= seed >> 17;
  seed ^= seed << 5;
  return seed * 2.3283064e-10f;
}
V noise() { return {rnd() * 2 - 1, rnd() * 2 - 1, rnd() * 2 - 1}; }
RTCScene sc;
vector<Tri> tri;
RTCRay ray(V o, V d, float far) {
  return {o.x, o.y, o.z, .025f, d.x, d.y, d.z, 0, far, ~0u, 0, 0};
}
bool clearRay(V p, V d, float far) {
  auto r = ray(p, d, far);
  rtcOccluded1(sc, &r);
  return r.tfar >= 0;
}
V sample(V o, V d, int ground, int samples, float u, float v,
         bool through = false) {
  RTCRayHit h{};
  h.ray = ray(o, d, 20000);
  h.hit.geomID = RTC_INVALID_GEOMETRY_ID;
  rtcIntersect1(sc, &h);
  V bg{.872f, .862f, .852f}, p, n, col;
  bool dark = ground == 2;
  if (dark) {
    float falloff = expf(-6.7f * (u * u + (v + .07f) * (v + .07f)));
    bg = V{.005f, .009f, .017f} + V{.094f, .114f, .15f} * falloff +
         V{.016f, .021f, .026f} * max(0.f, 1 - 3.4f * abs(v - .31f));
  }
  bool floor = h.hit.geomID == RTC_INVALID_GEOMETRY_ID;
  float shine = 0, glow = 0;
  if (floor) {
    if (!ground)
      return bg;
    p = o - d * (o.z / d.z);
    n = {0, 0, 1};
    if (p.dot(p) > 8.e6f)
      return bg;
  } else {
    p = o + d * h.ray.tfar;
    n = V{h.hit.Ng_x, h.hit.Ng_y, h.hit.Ng_z}.norm();
    if (n.dot(d) > 0)
      n = n * -1;
    auto &t = tri[h.hit.primID];
    V smooth =
        (t.n0 * (1 - h.hit.u - h.hit.v) + t.n1 * h.hit.u + t.n2 * h.hit.v)
            .norm();
    if (n.dot(smooth) > .62)
      n = smooth;
    col = t.col;
    shine = t.shine;
    glow = t.glow;
    if (glow == -2) {
      // A small twill weave in the studio finish.
      float a = (p.x + p.y * .72f + p.z) * 1.53f,
            b = (p.x * .8f - p.y - p.z * .57f) * 1.53f;
      float k = (int(floorf(a)) + int(floorf(b))) & 3;
      float sheen = 0.5f + 0.5f * cosf(6.283f * (k < 2 ? a : b));
      col = col * (.77f + .55f * sheen);
      shine *= .66f + .67f * sheen;
      glow = 0;
    }
  }
  auto l = V{.6f, -.32f, .87f}.norm(), f = V{.18f, .93f, .6f}.norm(),
       b = V{-.85f, .15f, .75f}.norm();
  float ao = 0, key = 0;
  p = p + n * .04f;
  for (int i = 0; i < samples; i++) {
    V r = noise();
    while (r.dot(r) > 1)
      r = noise();
    V a = (n + r.norm()).norm();
    ao += clearRay(p, a, floor ? 630 : 145);
    V light = (l + noise() * .39f).norm();
    key += max(0.f, n.dot(light)) * clearRay(p, light, 3500);
  }
  key /= samples;
  ao /= samples;
  if (floor)
    return bg * (min(1.f, .23f + .54f * ao + .33f * key));
  float rim = powf(1 + min(0.f, n.dot(d)), 3);
  float spec = powf(max(0.f, n.dot((l - d).norm())), 32) * key +
               .42f * powf(max(0.f, n.dot((f - d).norm())), 42) +
               .7f * powf(max(0.f, n.dot((b - d).norm())), 30);
  V light =
      V{1, .96f, .91f} * (key * .86f) +
      V{.86f, .935f, 1} * ((.20f + n.z * .12f + .44f * max(0.f, n.dot(f)) +
                            .72f * max(0.f, n.dot(b))) *
                           (.14f + .86f * ao));
  V ref = d - n * (2 * n.dot(d));
  float softbox = .33f * expf(-70 * powf(ref.z - .50f, 2.f)) +
                  .23f * expf(-145 * powf(ref.y + .68f, 2.f)) +
                  .19f * expf(-125 * powf(ref.x + .36f, 2.f));
  spec += softbox * ao;
  if (dark) {
    float edge = powf(max(0.f, n.dot(V{-.47f, -.84f, .44f}.norm())), 5);
    float back = powf(max(0.f, n.dot(V{-.3f, .85f, .54f}.norm())), 6);
    light = light * .83f + V{.9f, .93f, 1} * (edge * 1.45f * ao) +
            V{1, .89f, .86f} * (back * .87f * ao);
    spec *= .84f;
    spec += .12f * expf(-85 * powf(ref.x - .34f, 2.f)) * ao;
    spec += .125f * expf(-110 * powf(ref.z - .72f, 2.f)) * ao;
  }
  V finish =
      col * (light + V{1, 1, 1} * max(0.f, glow)) +
      V{1, .99f, 1} * ((spec + (dark ? .45f : .26f) * rim) * shine * ao);
  if (glow == -1 && !through) {
    V inner = sample(p + d * (3.35f / max(.25f, abs(n.dot(d)))), d, ground,
                     samples, u, v, true);
    finish = finish + inner * (.105f * (1 - rim));
  }
  if (through)
    finish = finish + col * .36f;
  for (float *c : {&finish.x, &finish.y, &finish.z})
    if (*c > .63f) *c = .63f + .37f * (1.f - expf(-(*c - .63f) / .49f));
  return finish;
}
int main(int argc, char **argv) {
  if (argc != 12)
    return 2;
  int W = atoi(argv[1]), H = atoi(argv[2]), samples = atoi(argv[3]);
  float span = atof(argv[4]), az = atof(argv[5]), el = atof(argv[6]);
  V center{float(atof(argv[7])), float(atof(argv[8])), float(atof(argv[9]))};
  int num = atoi(argv[10]), ground = atoi(argv[11]);
  tri.resize(num);
  if (fread(tri.data(), sizeof(Tri), num, stdin) != size_t(num))
    return 3;
  RTCDevice dev = rtcNewDevice(nullptr);
  sc = rtcNewScene(dev);
  auto g = rtcNewGeometry(dev, RTC_GEOMETRY_TYPE_TRIANGLE);
  V *vert = (V *)rtcSetNewGeometryBuffer(g, RTC_BUFFER_TYPE_VERTEX, 0,
                                         RTC_FORMAT_FLOAT3, 12, 3 * num);
  unsigned *ind = (unsigned *)rtcSetNewGeometryBuffer(
      g, RTC_BUFFER_TYPE_INDEX, 0, RTC_FORMAT_UINT3, 12, num);
  for (int i = 0; i < num; i++) {
    vert[3 * i] = tri[i].a;
    vert[3 * i + 1] = tri[i].b;
    vert[3 * i + 2] = tri[i].c;
    for (int j = 0; j < 3; j++)
      ind[3 * i + j] = 3 * i + j;
  }
  rtcCommitGeometry(g);
  rtcAttachGeometry(sc, g);
  rtcReleaseGeometry(g);
  rtcCommitScene(sc);
  V eye{cosf(az) * cosf(el), sinf(az) * cosf(el), sinf(el)},
      right{-sinf(az), cosf(az), 0}, up = eye.cross(right);
  vector<unsigned char> img(W * H * 3);
#pragma omp parallel for schedule(dynamic, 4)
  for (int j = 0; j < H; j++)
    for (int i = 0; i < W; i++) {
      seed = 1 + j * W + i;
      V color{};
      for (int k = 0; k < 4; k++) {
        V p = center +
              right * ((i + .25f + .5f * (k % 2) - W * .5f) * span / W) +
              up * ((H * .5f - j - .25f - .5f * (k / 2)) * span / W);
        color = color + sample(p + eye * 5000, eye * -1, ground, samples,
                               float(i) / W - .5f, float(j) / H - .5f) *
                            .25f;
      }
      for (int c = 0; c < 3; c++)
        img[(j * W + i) * 3 + c] =
            255.f * powf(clamp((&color.x)[c], 0.f, 1.f), .45455f);
    }
  fwrite(img.data(), 1, img.size(), stdout);
}
