// SPDX-License-Identifier: LicenseRef-Lida
// LidaHaloEngine の描画。座標は右手系・上 +Z・単位 m。色は線形。
cbuffer Frame : register(b0) {
  row_major float4x4 VP, LVP0, LVP1, IVP;
  float4 cam, sun, sunCol, horizon, top, headc, sky, look, post, fx, size, extra, gi, gnd, opt, lampW, lens, mirr, wind, actorPos, actorOpt, spare[7], lampK, eyeF, eyeR, eyeU; }   // sun: 向き+強さ  sky: 雲,星,霞,時刻  look: 種類,影の濃さ,ぼかし,線の太さm  post: にじみ,彩度,露出,周辺減光  fx: 集中線,x,y,閃光  size: 幅,高さ,1画素の角度,影の分け目  extra: 平行投影か  gi: 照り返し,広さ,−,灯りの数  lens: ピントの奥行き,ぼけの係数,最大の画素,使うか  mirr: 映り込み  wind: 吹く向き,強さ,むら  actorPos: 人物足元xyz,押し分け半径  actorOpt: 押し分け強さ,高さ幅  gnd: 地面の明るさ  opt: 計算した空,影のぼけ,奥行きの換算  lampK・lampW: 夜の色を元へ戻す倍率（人物・ワールド）
cbuffer Mat : register(b1) { float4 base, shade, p0, p1, noiseCol, p2, irisA, irisB, p3, p4; }     // p0: 球の法線,つや,縁の光,発光  p1: 模様の大きさ,量,線の倍率,役割  p2: 画像(1色 2瞳),頂点色,不透明度,霞  p3: 凹凸の種類,1mあたりの数,高さm,画像(1法線 2粗さ)  p4: 粗さ,金属,法線の強さ,毛羽  irisA.w: 光の透け  irisB.w: 裏も同じ法線
StructuredBuffer<float4> bones : register(t0); Texture2D tex : register(t1); Texture2D<float> shadow0 : register(t2); Texture2D<float> shadow1 : register(t3); Texture2D src : register(t4); Texture2D src2 : register(t5); Texture2D src3 : register(t6); Texture2D src4 : register(t7); Texture2DMS<float> depthMS : register(t4); Texture2D nrm : register(t8); Texture2D orm : register(t9); Texture2D skyImg : register(t10); TextureCube probe : register(t13);
cbuffer OneLight : register(b2) { row_major float4x4 LP; }
struct Contact { float4 sole, state, ground; }; // xy,角度,長さ / 幅,深さ,経過秒,残存率 / 標高,掘削,傾斜,予備
cbuffer Weather : register(b3) {
  float4 weather; // 接地数,雨粒数,水たまり量,雨量
  float4 film;    // 乱数オフセット,しぶき,氷の透明度,屈折率
  Contact steps[64];
  float4 body[43]; // VX32 人物の体に掛ける効果。1行目は数と、まわりを暗くする割合。続けて1つ14行（halo/vfx/body.py の pack）
  float4 gust[19]; // VX35 効果が起こす風。1行目は数。続けて1つ3行（halo/vfx/land.py の gusts）
}
SamplerState lin : register(s0); SamplerComparisonState cmp : register(s1); SamplerState clampS : register(s2);
struct VI { float3 p:POSITION; float3 n:NORMAL; float3 sn:SNORMAL; float2 uv:TEXCOORD; float4 c:COLOR; float ink:INK; float4 w:WEIGHTS; uint4 j:JOINTS; };
struct VO { float4 h:SV_Position; float3 p:P; float3 n:N; float2 uv:U; float4 c:C; float3 g:G; float3 r:R; float3 diffusion:DIFFUSION; float4 mcA:MODELUV0; float4 mcB:MODELUV1; };   // n 陰影の法線、g 形の法線、r 動く前の位置
float vn(float3 x);
// 風に揺れる草木と、人物の足元による草の押し分け。j：曲がる量、葉のはためき、株ごとのずれ（128以上は大きい木）、葉ごとのずれ。揺れの速さは株の中で1つにする（点ごとに変えると、時間とともに形が波打つ）。時刻だけで決まる
void blowAt(inout float3 p, uint4 j, float4 wind, float4 sky, float4 actorPos, float4 actorOpt) {
  if (j.x + j.y == 0) return;
  float ph = (j.z & 127) * .0495;
  if (wind.z > 0) {
    float b = j.x / 510., lp = j.w * .02464, t = sky.w; float2 d = wind.xy, e = float2(-d.y, d.x);
    float g = vn(float3(p.xy * .09 - d * t * (.35 + .55 * wind.z), t * .12)), load = wind.z * (1 + wind.w * (2.2 * g - 1.1)), w = j.z > 127 ? 1.5 : 4.6;   // むらは風下へ流れていく。大きい木ほどゆっくり揺れる
    float q = load * (1 + .38 * sin(t * w + ph) + .17 * sin(t * w * 1.71 + ph * 2.3)); q = 1.25 * (1 - exp(-max(q, 0) / 1.25)); p.xy += d * b * q + e * b * load * .22 * sin(t * w * .83 + ph * 3); p.z -= b * q * q * .42;
    if (j.y > 0) p += float3(sin(t * 6.7 + lp), sin(t * 7.9 + lp * 1.7), sin(t * 5.9 + lp * 2.9)) * (j.y / 255.) * (.008 + .030 * min(load, 1.6)) * smoothstep(0, .12, wind.z);
  }
  if (actorPos.w > 0 && j.z < 128 && j.x > 0) {   // 人物足元の草・花だけを外側へ自然に倒す（大木 j.z>=128 は除外）
    float dz = p.z - actorPos.z;
    float hBand = actorOpt.y > 0 ? actorOpt.y : 0.75;
    float hz = smoothstep(-0.30, -0.02, dz) * smoothstep(hBand, hBand * 0.35, dz);
    float2 diff = p.xy - actorPos.xy;
    float dist = length(diff);
    if (hz > 0 && dist < actorPos.w) {
      float t = saturate(1.0 - dist / actorPos.w);
      float fall = t * t * (3.0 - 2.0 * t);
      float2 dir = dist > 1e-4 ? diff / dist : float2(cos(ph), sin(ph));
      float tip = saturate((j.x / 255.0) * 6.5);   // 根元(0)は固定し、短い草の先端も十分に寝かせる
      float push = fall * tip * hz * actorOpt.x;
      float outLen = min(max(0.0, (actorPos.w - dist) * 0.85 + 0.08), 0.38) * push;
      p.xy += dir * outLen;
      p.z -= max(dz, 0.0) * 0.72 * push;
    }
  }
}
// VX35 当たりから外へ走る風。波が通ると草が倒れ、揺れ戻す。lay の分は倒れたまま残る。大きい木は少しだけ
void gusted(inout float3 p, uint4 j) {
  if (j.x == 0) return;
  float2 way = 0; float ph = (j.z & 127) * .0495;
  [loop] for (uint i = 0; i < (uint)gust[0].x; i++) {
    float4 a = gust[1+i*3], c = gust[2+i*3], e = gust[3+i*3];   // a 中心と届く距離、c 波の先・強さ・倒れたままの割合・波の幅、e 向き・渦・効く高さ
    float2 d = p.xy - a.xy; float r = length(d), s = c.x - r;
    if (r >= a.w || s <= 0 || abs(p.z - a.z) > e.w) continue;
    float2 u = r > 1e-3 ? d / r : float2(cos(ph), sin(ph)), n = u * (1 - .75 * min(1, length(e.xy))) + e.xy + float2(-u.y, u.x) * e.z;
    n /= max(length(n), 1e-4);
    float far = 1 - r / a.w, fall = far * (2 - far), x = s / c.w;
    float hit = smoothstep(0, .6, x) * exp(-x * .33), swing = .38 * sin(x * 2.6 + ph) * exp(-x * .2) * smoothstep(.6, 1.6, x);
    way += n * (c.y * fall * (hit + swing) + c.z * 2.2 * smoothstep(0, 1, x) * smoothstep(0, .3, far) * (1 + .10 * sin(sky.w * 6.3 + ph * 5) * min(1, abs(e.z))));
  }
  float q = length(way); if (q < 1e-4) return;
  way /= q; q = (1 - exp(-q)) * (.82 + .18 * sin(ph * 7.3));
  float b = j.x / 510.; bool tree = j.z > 127;
  p.xy += way * b * q * (tree ? .7 : 1.9); p.z -= b * q * q * (tree ? .2 : 1.45);
}
void blow(inout float3 p, uint4 j) { gusted(p, j); blowAt(p,j,wind,sky,actorPos,actorOpt); }
// 1株13ワード。形状と配置を共有し、三角形は従来と同じ描画順で参照する。
Buffer<uint> tuftDelta : register(t14);
float4 tuft4(uint p) {
  return asfloat(uint4(tuftDelta[p],tuftDelta[p+1],tuftDelta[p+2],tuftDelta[p+3]));
}
VO VSTuft(uint start : INSTANCE0, uint id : SV_VertexID) {
  VO o = (VO)0;
  uint faceByte = (id / 3) * 3, addr = start + (faceByte >> 2);
  uint shift = (faceByte & 3) * 8;
  uint high = shift > 8 ? tuftDelta[addr+1] << (32 - shift) : 0;
  uint key = ((tuftDelta[addr] >> shift) | high) & 0xffffffu;
  uint instance = (key >> 6) * 13, shape = tuftDelta[instance+11];
  uint vertex = (tuftDelta[shape + (key & 63)] >> (8 * (id % 3))) & 255;
  uint offset = shape + 64 + vertex * 5;
  float4 local = tuft4(offset), origin = tuft4(instance), turn = tuft4(instance+4);
  precise float3 q = local.xyz * float3(turn.xx, origin.w);
  q.xy += float2(-local.y, local.x) * turn.y;
  precise float3 rest = q + origin.xyz;
  precise float3 color = min(tuft4(instance+8).xyz * asfloat(tuftDelta[offset+4]), 6);
  precise float sway = local.w * turn.z;
  int bend = int(round(sway));
  // float64 で配置して最後に float32 へ直す従来経路に合わせる。
  // xyz の差各7bit、RGB・風は各2bit。桁落ちの大きな点だけ末尾の実値を使う。
  uint code = tuftDelta[tuftDelta[instance+12] + vertex];
  if (code & 0x80000000u) {
    uint at = code & 0x7fffffffu;
    rest = asfloat(uint3(tuftDelta[at], tuftDelta[at+1], tuftDelta[at+2]));
    color = asfloat(uint3(tuftDelta[at+3], tuftDelta[at+4], tuftDelta[at+5]));
    bend = int(tuftDelta[at+6]);
  } else {
    int3 dp = int3(code << 25, code << 18, code << 11) >> 25;
    int3 dc = int3(code << 9, code << 7, code << 5) >> 30;
    rest = asfloat(asint(rest) + dp);
    color = asfloat(asint(color) + dc);
    bend += int(code << 3) >> 30;
  }
  float3 p = rest;
  blow(p, uint4(bend, 0, uint(turn.w), 0));
  o.r = rest; o.p = p; o.n = o.g = float3(0,0,1);
  o.uv = 0; o.c = float4(color, 1);
#ifdef HALO_HISTORY
  o.uv = float2(bend,turn.w);
#endif
  o.h = mul(VP, float4(p, 1));
  return o;
}
void skin(inout float3 p, inout float3 n, VI v) {
  if(v.ink==-37) return; // MC37: CPU で変形済み
  float s = dot(v.w, 1); if (s < .001) { blow(p, v.j); return; } float3 q = 0, m = 0;
  [unroll] for (int i = 0; i < 4; i++) { uint k = v.j[i] * 3; float4 a = bones[k], b = bones[k + 1], c = bones[k + 2]; q += v.w[i] * float3(dot(a, float4(p, 1)), dot(b, float4(p, 1)), dot(c, float4(p, 1))); m += v.w[i] * float3(dot(a.xyz, n), dot(b.xyz, n), dot(c.xyz, n)); }
  p = q / s; n = normalize(m); }
// 布の裏側が見えている点だけ、画面上の位置を変えずに奥へずらす。irisB.w が負のとき、2で割った余りが量 m（Material.behind）。真横を向く所では0
float tucked(float3 p, float3 n, float4 h) {
  float3 e = normalize(p - cam.xyz);
  float4 q = mul(VP, float4(p + e * fmod(-irisB.w, 2) * smoothstep(0, .3, dot(normalize(n), e)), 1));
  return max(h.z, q.z / q.w * h.w);
}
VO VSMain(VI v) { VO o; float3 p = v.p, n = v.n, q = v.p, g = v.sn; skin(p, n, v); skin(q, g, v); o.g = g; o.p = p; o.n = n; o.uv = v.uv; o.c = v.c; o.r = v.p; o.h = mul(VP, float4(p, 1));
  // 測定材質の未使用の頂点色αに格納したRGBを、補間の前に分ける。
  o.mcA = float4(0,0,0,dot(v.w,1)>.001); o.mcB = 0;   // w：骨で動く（VX32 体の効果は、この印のある人物だけ）
  if(v.ink==-37) {
    o.mcA = v.w;
    o.mcB = float4(v.sn,asfloat(v.j.x | (v.j.y<<8) | (v.j.z<<16) | (v.j.w<<24)));
    o.g = v.n;
  }
  else if (v.w.y > .001 && dot(v.w,1) < .001) o.mcB.x = v.w.y;   // R25 骨で動かない部品のぬれ。重みの欄に (-ぬれ, ぬれ, 0, 0)（world/snow.py）
  if (irisB.w < 0) o.h.z = tucked(p, g, o.h);
  uint packed = (uint)max(0, v.c.a);
  o.diffusion = float3(packed & 255, (packed >> 8) & 255, (packed >> 16) & 255) / 255.0;
  return o;
}
float bodyShadow(VI v, float3 p);   // VX32 溶けて消えた所は影も落とさない
float4 VSShadow0(VI v, out float cut : SV_ClipDistance0) : SV_Position { float3 p = v.p, n = v.n; skin(p, n, v); cut = bodyShadow(v, p); return mul(LVP0, float4(p, 1)); }
float4 VSShadow1(VI v, out float cut : SV_ClipDistance0) : SV_Position { float3 p = v.p, n = v.n; skin(p, n, v); cut = bodyShadow(v, p); return mul(LVP1, float4(p, 1)); }
float4 VSShadowL(VI v, out float cut : SV_ClipDistance0) : SV_Position { float3 p = v.p, n = v.n; skin(p, n, v); cut = bodyShadow(v, p); return mul(LP, float4(p, 1)); }
// 抜きのある面だけ。太陽の近・遠と局所光の投影を同じLPで受ける。
float4 VSShadowMask(VI v, out float2 uv : TEXCOORD0, out float cut : SV_ClipDistance0) : SV_Position {
  uv = v.uv;
  return VSShadowL(v, cut);
}
VO VSInk(VI v) {
  // 輪郭の押し出し量と内部散乱は独立。
  VO o; float3 p = v.p, n = v.sn; skin(p, n, v); float d = distance(p, cam.xyz); float px = extra.x > .5 ? size.z : d * size.z; float fade = extra.x > .5 ? 1. : saturate(12 / d);      // 近くでは実寸、遠くでは画素で頭打ち（平行投影は全点で一定の画素幅）
  float push = floor(v.ink * .5); v.ink -= push * 2;      // 2の位より上は、線を奥へずらす量 mm（Part.ridge）
  float w = look.w * p1.z * v.ink; w = clamp(w, 0, px * 3.2); w = max(w, min(v.ink * p1.z, 1) * px * .55 * step(.02, v.ink)) * fade; p += n * w; o.p = p; o.n = n; o.g = n; o.r = v.p; o.uv = v.uv; o.c = float4(v.c.rgb, v.ink); o.h = mul(VP, float4(p, 1)); o.h.z += o.h.w * 2e-5;
  if (push > 0) { float4 e = mul(VP, float4(p + (p - cam.xyz) / d * push * 1e-3, 1)); o.h.z = max(o.h.z, e.z / e.w * o.h.w); }      // すぐ後ろに別の面があれば隠れ、背景なら出る
  if (irisB.w < 0) o.h.z = tucked(p, n, o.h);
  o.mcA=float4(0,0,0,dot(v.w,1)>.001); o.mcB=0; o.diffusion = 0;
  return o; }   // 太さ0の点は飛ばさず、画素で消す（太さのある点とつながる面が伸びるため）

float h21(float2 p) { p = frac(p * float2(123.34, 456.21)); p += dot(p, p + 45.32); return frac(p.x * p.y); }
// frac の前の丸めが変わると、同じ区画でも別の葉や石が選ばれる。DX11/11On12 共通の計算順にする。
precise float h31(float3 p) { p = frac(p * .1031); p += dot(p, p.zyx + 31.32); return frac((p.x + p.y) * p.z); }
float vn(float3 x) { float3 i = floor(x), f = frac(x); f = f * f * (3 - 2 * f); return lerp(lerp(lerp(h31(i), h31(i + float3(1,0,0)), f.x), lerp(h31(i + float3(0,1,0)), h31(i + float3(1,1,0)), f.x), f.y), lerp(lerp(h31(i + float3(0,0,1)), h31(i + float3(1,0,1)), f.x), lerp(h31(i + float3(0,1,1)), h31(i + 1), f.x), f.y), f.z); }
float fbm(float3 p, int n) { float a = .5, s = 0; for (int i = 0; i < n; i++) { s += a * vn(p); p = p * 2.03 + 17.1; a *= .5; } return s; }

// VX32 人物の体に掛ける効果。模様は休止の体の位置で決めるので、動いても体に貼り付く
float bodyNoise(float3 q, float kind) { return kind > 5 ? h31(floor(q) + .5) : saturate((fbm(q, 3) / .875 - .5) * 1.7 + .5); }
float bodyMask(int j, float3 p) { float4 a = body[j + 7]; return a.w > 0 ? 1 - smoothstep(.55, 1, distance(p, a.xyz) / a.w) : 1; }
// 進む向きに沿って 0〜1。up・down は今の姿勢の高さ（lean に 2 を足した印）、ほかは休止の体の向き
float bodyLine(int j, float3 q, float3 p) { float4 d = body[j + 2]; return body[j + 1].w > 1.5 ? saturate(dot(p, d.xyz) + d.w) : dot(q, d.xyz) + d.w; }
float bodyKeep(int j, float3 q, float3 p) {   // 0 より下は消えた所。縁の幅までは光る
  float4 d = body[j]; if (d.x <= 0) return 9;
  return lerp(bodyNoise(q * d.z, d.w), bodyLine(j, q, p), body[j + 1].w > 1.5 ? body[j + 1].w - 2 : body[j + 1].w) + 3 * (1 - bodyMask(j, p)) - (d.x * (1 + 2 * d.y) - d.y); }
float bodyShadow(VI v, float3 p) {
  float k = 1; if (dot(v.w, 1) > .001 && v.ink != -37) [loop] for (int i = 0; i < (int)body[0].x; i++) k = min(k, bodyKeep(1 + 14 * i, v.p, p)); return k; }
// 材質の種類（render.py の GLOW。irisB.w に 2×番号で入っている。負の値は裏地で、番号は絶対値から読む）ごとの、光らせる割合
float bodyPick(int j) { int k = (int)(abs(irisB.w) * .5); return body[j + 11 + k / 4][k % 4]; }
float bodyFace(float3 p) { return (int)(abs(irisB.w) * .5) == 1 ? smoothstep(.11, .19, distance(p, headc.xyz)) : 1; }   // 顔の肌には模様や灯りを乗せない
// 選んだ所が灯る。起点から外へ順に点き、点いた後は光の脈が外へ流れる。tone は点の色の明るさで、羽の筋や彫りを残す
float bodyGlow(int j, float3 q, float tone, float nv) {
  float4 o = body[j + 9], r = body[j + 10]; float d = distance(q, o.xyz) * o.w + .06 * (vn(q * 19) - .5), f = r.x - d, on = smoothstep(0, .035, f);
  float3 way = normalize(q - o.xyz + 1e-5) * 21; float e = d * 5 - r.z * 4;      // 起点から外へ伸びる筋。羽枝や縫い目の向きにそろい、光が流れて見える
  float n = smoothstep(.25, .8, vn(way + float3(e, -e, e) * .55) * .6 + vn(way * 2.7 + float3(-e, e, e)) * .4), wave = pow(.5 + .5 * cos(6.2832 * (d * 1.35 - r.z)), 4);
  return on * ((.10 + .30 * n + r.w * wave * (.15 + 1.35 * n)) * (.30 + .70 * nv) * (.20 + 1.0 * tone * tone) + 1.7 * exp(-f * f / (r.y * r.y))); }
float3 bodyColor(float3 c, float3 q, float3 p, float3 N, float tone, bool ink, inout float cover, inout float glow, inout float cut) {
  float3 V = normalize(cam.xyz - p); float nv = abs(dot(N, V));
  [loop] for (int i = 0; i < (int)body[0].x; i++) {
    int j = 1 + 14 * i; float keep = bodyKeep(j, q, p); cut = min(cut, keep);
    float m = bodyMask(j, p) * bodyPick(j), amt = body[j + 3].w * m, lum = saturate(dot(c, float3(.2126, .7152, .0722)) * 1.7);
    c = lerp(c, body[j + 3].rgb * lerp(1, .35 + .9 * lum, body[j + 6].z), amt); cover = max(cover, amt);
    float3 add = 0;
    if (!ink) add += body[j + 4].rgb * pow(1 - nv, body[j + 4].w) * (.45 + .55 * saturate(N.z * .8 + .5));
    if (body[j + 8].w > 0) { float k = bodyGlow(j, q, tone, nv) * body[j + 8].w * bodyFace(p); float3 s = body[j + 8].rgb; add += lerp(s, max(s.r, max(s.g, s.b)), saturate(k * .42 - .34)) * k; }   // 強い所ほど白い芯になる
    float4 w = body[j + 6]; float3 g = body[j + 5].rgb; float x = 0, l = bodyLine(j, q, p);
    if (w.w > 0) {
      float3 r = q * w.x;
      if (w.w < 1.5) { float a = vn(r) * .7 + vn(r * 2.1 + 7) * .3, b = vn(r * 1.3 + 31); float2 e = 1 - abs(2 * float2(a, b) - 1);      // 脈：光が線の上を流れる
        float t = body[j + 5].w * .16; x = smoothstep(1 - t, 1 - t * .25, max(e.x, e.y)) * (.25 + 1.1 * pow(.5 + .5 * sin(6.2832 * (l * 1.6 - w.y) + 5 * vn(r * .4)), 3)); }
      else if (w.w < 2.5) { float a = frac(w.y - l * w.x); x = .55 * pow(saturate(1 - a / max(body[j + 5].w, .01)), 2) + 1.3 * exp(-a * a * 2600); }   // 走査：細い光の線が体を通り抜け、後ろへ薄く尾を引く
      else { float3 a = floor(r), b = abs(frac(r) - .5); float h = h31(a + floor(w.y * 6) * 13.7);                                           // 升目：区画ごとにまたたく
        x = (h < body[j + 5].w) * (.35 + .65 * smoothstep(.38, .47, max(b.x, max(b.y, b.z)))); }
      add += g * x * bodyFace(p);
    }
    c = c * (1 - .72 * m * saturate(max(add.r, max(add.g, add.b)))) + add * m * (ink ? .5 : 1);   // 明るい服の上でも色が残るように、下の色を引いてから足す
    float heat = fmod(body[j].w, 10), e = body[j].x > 0 ? 1 - smoothstep(0, max(body[j].y, 1e-3), keep) : 0;
    if (body[j].x > 0 && heat > 0) {                                       // 縁の手前は、体が光に変わっている
      float h = pow(1 - smoothstep(body[j].y * .5, body[j].y * .5 + heat, keep), 1.6), top = max(body[j + 1].r, max(body[j + 1].g, body[j + 1].b)); float3 s = body[j + 1].rgb / max(top, 1e-3);
      c = lerp(c, s * (ink ? .55 : .20 + .75 * lum) + lerp(s, 1, .35) * (.75 * pow(1 - nv, 2.2)), h * .92); glow = max(glow, h * .7); }
    c = lerp(c, body[j + 1].rgb + (1 - smoothstep(0, max(body[j].y * .3, 1e-3), keep)) * max(body[j + 1].r, max(body[j + 1].g, body[j + 1].b)) * .8, e);
    glow = max(glow, max(e, saturate(max(add.r, max(add.g, add.b)) * m)));
  }
  return c; }

// 木と岩は原形を共有。CPUで展開した座標、法線、色、材質座標との丸め差も戻す。
Buffer<uint4> groveFix : register(t15);
struct Place { float4 origin, turn, tint, shift; };
VI placed(uint start, uint corner) {
  // 奥行きが同じ面の前後を保つ。1参照は配置番号16bitと原形の三角番号16bit。
  uint face = corner/3;
  uint key = groveFix[start+face/4][face%4];
  uint row = (key>>16)*5;
  uint4 baseRow = groveFix[row+4];
  uint id = groveFix[baseRow.x+(key&65535)][corner%3];
  uint pos = baseRow.y + id*3;
  Place at;
  at.origin=asfloat(groveFix[row]); at.turn=asfloat(groveFix[row+1]);
  at.tint=asfloat(groveFix[row+2]); at.shift=asfloat(groveFix[row+3]);
  VI v = (VI)0;
  float4 local = asfloat(groveFix[pos]);
  v.p=local.xyz; v.ink=local.w; v.n=asfloat(groveFix[pos+1].xyz); v.c.rgb=asfloat(groveFix[pos+2].xyz);
  uint4 code = groveFix[baseRow.z + id];
  precise float3 p = float3(v.p.x*at.turn.x - v.p.y*at.turn.y,
                           v.p.y*at.turn.x + v.p.x*at.turn.y, v.p.z*at.origin.w) + at.origin.xyz;
  precise float3 n = float3(v.n.x*at.turn.z - v.n.y*at.turn.w,
                           v.n.y*at.turn.z + v.n.x*at.turn.w, v.n.z);
  precise float3 col = v.c.rgb * at.tint.rgb;
  precise float3 uv = at.tint.w > 1.5 ? p : at.tint.w > .5 ? v.p + at.shift.xyz : float3(0,0,1);
  if (code.w == 0xffffffffu) {
    uint4 a = groveFix[code.x], b = groveFix[code.x+1], c = groveFix[code.x+2];
    p = asfloat(a.xyz); n = asfloat(b.xyz); col = asfloat(c.xyz);
    uv = asfloat(uint3(a.w,b.w,c.w)); code.w = code.y;
  } else {
    p   = asfloat(asint(p)   + (asint(code.xyz << 24) >> 24));
    n   = asfloat(asint(n)   + (asint(code.xyz << 16) >> 24));
    col = asfloat(asint(col) + (asint(code.xyz << 8) >> 24));
    uv  = asfloat(asint(uv)  + (asint(code.xyz) >> 24));
  }
  v.p = p; v.n = v.sn = n; v.c = float4(col,uv.z); v.uv = uv.xy;
  v.j = (code.w >> uint4(0,8,16,24)) & 255; v.w = 0;
  return v;
}
VO VSGrove(uint start:PLACE0, uint id:SV_VertexID) { return VSMain(placed(start,id)); }
VO VSGroveInk(uint start:PLACE0, uint id:SV_VertexID) { return VSInk(placed(start,id)); }
float4 VSGrove0(uint start:PLACE0, uint id:SV_VertexID):SV_Position { float k; return VSShadow0(placed(start,id),k); }
float4 VSGrove1(uint start:PLACE0, uint id:SV_VertexID):SV_Position { float k; return VSShadow1(placed(start,id),k); }
float4 VSGroveL(uint start:PLACE0, uint id:SV_VertexID):SV_Position { float k; return VSShadowL(placed(start,id),k); }

// EI09〜11。spare[4..5]は雲底m・高さm・消散係数・被覆率。spare[6]は風・標本数・光芒。
float cloudDensity(float3 p, float4 layer) {
  float h = (p.z-layer.x)/layer.y;
  float3 q = float3((p.xy-spare[6].xy*sky.w)/layer.y, h);
  float detail = fbm(q * float3(.57,.57,1.12) + layer.x*.003, 4);
  float envelope = smoothstep(0,.16,h)*(1-smoothstep(.55,1,h));
  return smoothstep(.74-.62*layer.w,.92-.62*layer.w,detail)*envelope;
}
// R25 平らな雲の影。spare[4]は 1 mあたりの模様の進み・影の濃さ・模様の流れ（毎秒）。空に描く雲と同じ模様を、太陽の向きで地面へ写す。
bool flatClouds() { return spare[6].z<=0 && spare[4].x>0; } // 影の濃さが0になっても、空の模様の座標は変えない
float2 cloudSlide(float2 at) { return at*spare[4].x - spare[4].zw*sky.w; }
float flatShadow(float3 p) {
  float2 u = sun.xy/(sun.z+.16)*1.25 + cloudSlide(p.xy);
  float a = .60-.24*sky.x, m = smoothstep(a-.01, a+.075, fbm(float3(u,0),3)+.055);                 // .055 は、空の側だけにある細かい3段の平均
  return 1 - spare[4].y*m*smoothstep(.06,.30,sun.z);                                              // 日の出と日の入りは影が速く流れすぎるので消す
}
float cloudShadow(float3 p) {
  float optical=0;
  [branch] if(flatClouds() && spare[4].y>0 && sky.x>=1e-4 && sun.z>.06) return flatShadow(p);
  [branch] if(spare[6].z>0 && sun.z>.001) {
    [unroll] for(int j=0;j<2;j++) {
      float4 layer=spare[4+j];
      float low=max(layer.x,p.z), dh=layer.x+layer.y-low;
      if(layer.z>0 && layer.w>0 && dh>0) {
        float stepM=dh/(4*sun.z);
        [loop] for(int k=0;k<4;k++) {
          float t=(low-p.z)/sun.z+(k+.5)*stepM;
          optical+=cloudDensity(p+sun.xyz*t,layer)*stepM*layer.z;
        }
      }
    }
  }
  return exp(-optical);
}
float3 cloudSky(float3 clearSky,float3 d) {
  float trans=1; float3 color=0;
  float cosSun=saturate(dot(d,sun.xyz));
  [unroll] for(int j=0;j<2;j++){
    float4 layer=spare[4+(d.z<0?1-j:j)];
    float dz=abs(d.z)<.0001?(d.z<0?-.0001:.0001):d.z;
    float a=(layer.x-cam.z)/dz, b=(layer.x+layer.y-cam.z)/dz;
    float begin=max(0,min(a,b)), endT=min(max(a,b),layer.y*65);
    if(layer.z>0 && layer.w>0 && endT>begin){
      float stepM=(endT-begin)/spare[6].z;
      [loop] for(int k=0;k<(int)spare[6].z && trans>.005;k++){
        float t=begin+(k+.5)*stepM;
        float3 p=cam.xyz+t*d;
        float rho=cloudDensity(p,layer);
        if(rho>.0001) {
          float occ=cloudDensity(p+sun.xyz*layer.y*.25,layer);
          float light=saturate(.55+.5*(rho-occ)+.35*((p.z-layer.x)/layer.y-.5)-.38*occ);
          if(look.x==0) light=.25+.62*smoothstep(.48,.54,light);
          float3 cloud=lerp(horizon.rgb*.38, sunCol.rgb*(.45+.55*saturate(sun.w*.28)),light);
          cloud+=sunCol.rgb*pow(cosSun,15)*.38*(1-occ);
          cloud=lerp(horizon.rgb,cloud,exp(-t/layer.y*.024));
          float opacity=1-exp(-rho*layer.z*stepM);
          color+=trans*opacity*cloud;
          trans*=1-opacity;
        }
      }
    }
  }
  // 水平近くでは光路長の打ち切りを遠景の霞へなじませる。
  float horizonFade=smoothstep(.018,.16,abs(d.z));
  if((cam.z>spare[4].x && cam.z<spare[4].x+spare[4].y) ||
     (cam.z>spare[5].x && cam.z<spare[5].x+spare[5].y)) horizonFade=1;
  return lerp(clearSky,color+trans*clearSky,horizonFade);
}
float3 cloudAir(float3 p, float3 c){
  float3 delta=p-cam.xyz;
  float t=exp(-length(delta)*sky.z/110);
  float3 air=horizon.rgb;
  [branch] if(spare[6].z>0 && spare[6].w>0){
    float beam=0;
    [loop] for(int k=0;k<4;k++) beam+=cloudShadow(cam.xyz+delta*((k+.5)*.25));
    air+=sunCol.rgb*spare[6].w*beam*.25*pow(saturate(dot(normalize(delta),sun.xyz)),4);
  }
  return lerp(air,c,t);
}
float3 skyTex(float3 d, float l);
float3 skyColor(float3 d, bool full) {
  float3 c = lerp(horizon.rgb, top.rgb, smoothstep(0, .55, d.z)); if (d.z < 0) c = horizon.rgb; float sd = dot(d, sun.xyz); if (opt.x > .5) c = skyTex(d.z < 0 ? normalize(float3(d.xy, .001)) : d, 0); if (!full) return c;
  if (sky.y > 0 && d.z > 0) { float3 q = d * 260; float3 i = floor(q); float r = h31(i); float3 o = frac(q) - .5; c += sky.y * step(.9975, r) * smoothstep(.45, .1, length(o)) * smoothstep(.02, .3, d.z) * float3(1, .97, .9) * (.6 + .4 * sin(sky.w * 3 + r * 900)); }
  float disk = spare[6].z>0 ? saturate(sun.w/3.2) : 1;
  if (opt.x < .5) c = lerp(c, sunCol.rgb, disk * .32 * pow(saturate((sd - .8) / .2), 2)); c = lerp(c, sunCol.rgb * 1.6, disk * smoothstep(.99905, .99935, sd));
  [branch] if(spare[6].z>0) return cloudSky(c,d);
  if (sky.x > 0 && d.z > 0) {
    float2 q = d.xy / (d.z + .16); float3 u = float3(q * 1.25 + (flatClouds() ? cloudSlide(cam.xy) : (float2)(sky.w * .006)), 0); float n = fbm(u, 6), n2 = fbm(u + float3(normalize(sun.xy + 1e-4) * .10, 0), 5); float a = .60 - .24 * sky.x; float m = smoothstep(a, a + .10, n) * smoothstep(.01, .14, d.z); float lum = saturate(dot(horizon.rgb, .4)); float li = smoothstep(-.03, .07, n - n2 + .02);
    float3 cs = lerp(horizon.rgb, top.rgb, .35) * .80, cl = lerp(horizon.rgb, sunCol.rgb * lum * 1.25 + .02, .62) * 1.12; c = lerp(c, lerp(cs, cl, li), m * .92); }
  return c; }

cbuffer Lighting : register(b5) { float4 lt[2048]; }
Texture2D ltA : register(t23);
Texture2D ltB : register(t24);
Texture2DMS<float4> ltInfo : register(t25);
Texture2D<float> ltZ : register(t26);
float shadowAt(float3 p, float3 n, float off) {
  p += sun.xyz * off + n * .004; float4 a = mul(LVP0, float4(p, 1)); float s = 0; float3 u = float3(a.x * .5 + .5, .5 - a.y * .5, a.z);
  if (all(abs(a.xy) < .97)) { for (int x = -1; x <= 1; x++) for (int y = -1; y <= 1; y++) s += shadow0.SampleCmpLevelZero(cmp, u.xy + float2(x, y) * (lt[0].w>0?lt[0].w:1) / 4096., u.z - .0006); return s / 9; }
  a = mul(LVP1, float4(p + n * .05, 1)); u = float3(a.x * .5 + .5, .5 - a.y * .5, a.z); if (any(abs(a.xy) > .98)) return 1;
  for (int x = -1; x <= 1; x++) for (int y = -1; y <= 1; y++) s += shadow1.SampleCmpLevelZero(cmp, u.xy + float2(x, y) * (lt[0].w>0?lt[0].w:1) / 4096., u.z - .0012); return s / 9; }

// 場面の灯り。人物には陰影として、ワールドには夜の色を元へ戻しながら当てる。影は近い4つまで
struct Lamp { float4 p, c; row_major float4x4 m; };   // p：位置と届く距離  c：色×強さと影の面の番号（−1 なし、−2 方向ごとの見通し）
StructuredBuffer<Lamp> lampList : register(t11); Texture2DArray<float> lampSh : register(t12);
float lampShadow(Lamp l, float3 p, float3 n) {
  if (l.c.w < 0) return 1; float3 d = normalize(l.p.xyz - p); float4 a = mul(l.m, float4(p + n * .006 + d * .012, 1)); if (a.w <= 1e-3) return 1; a.xyz /= a.w; float e = saturate((1 - max(abs(a.x), abs(a.y))) * 12); if (e <= 0) return 1;
  float s = 0; for (int x = -1; x <= 1; x++) for (int y = -1; y <= 1; y++) s += lampSh.SampleCmpLevelZero(cmp, float3(a.x * .5 + .5 + x * 1.4 / 2048, .5 - a.y * .5 + y * 1.4 / 2048, l.c.w), a.z - .0004); return lerp(1, s / 9, e); }
// VX28 影の面を使わない見通し。灯りから見た球を16×16に開き、1つの数へ4方向ぶんの距離（6ビットずつ）を入れて、灯りの並びの後ろの4つの m に置く。m の先頭は 表の番号、測った所（近い灯りで分け合う）、測った距離
static float openTable = -1, openValue = 1;   // 続く灯りが同じ表なら、計算し直さない
float lampOpen(Lamp l,float3 p) {
  [branch] if(l.m[0][0]==openTable) return openValue;
  float3 d=p-l.m[0].yzw; float q=length(d), wide=l.m[1][0]; d/=max(1e-5,abs(d.x)+abs(d.y)+abs(d.z));
  float2 e=d.z>=0?d.xy:(1-abs(d.yx))*(d.xy>=0?1.:-1.); e=(e*.5+.5)*16-.5;
  int2 a=int2(floor(e)); float2 f=e-a; f=f*f*(3-2*f); float s=0;
  [unroll] for(int k=0;k<4;k++) {
    int2 o=int2(k&1,k>>1), c=a+o; float2 w=o?f:1-f;
    if(c.x<0||c.x>15) { c.x=clamp(c.x,0,15); c.y=15-c.y; } if(c.y<0||c.y>15) { c.y=clamp(c.y,0,15); c.x=15-c.x; }
    int i=c.x+16*c.y, n=i>>2; float4 row=lampList[(int)l.m[0][0]+(n>>4)].m[(n>>2)&3]; uint v=(uint)row[n&3]; float r=((v>>(6*(i&3)))&63u)/63.; r*=r*wide;
    s+=w.x*w.y*saturate(1-(q-r)/(.05+.12*r)); }
  openTable=l.m[0][0]; openValue=s; return s; }
// LT06 矩形光源。中心から描いた影の深度で遮蔽物までの距離を推定し、
// 受光面から見た光源の二辺を投影する。標本は時間・画素に依存させない。
float areaShadow(Lamp l,int j,float3 p,float3 n) {
  if(l.c.w<0)return 1;
  float3 toP=p-l.p.xyz;
  float4 clip=mul(l.m,float4(p,1));
  if(clip.w<=.35)return 1;
  float3 ndc=clip.xyz/clip.w;
  float fade=saturate((1-max(abs(ndc.x),abs(ndc.y)))*12);
  if(fade<=0)return 1;
  float2 uv=ndc.xy*float2(.5,-.5)+.5;
  float4 U=mul(l.m,float4(lt[j+2].xyz,0)), V=mul(l.m,float4(lt[j+3].xyz,0));
  float2 X=(U.xy-U.w*ndc.xy)*float2(.5,-.5);
  float2 Y=(V.xy-V.w*ndc.xy)*float2(.5,-.5);
  float invZ=rcp(clip.w);
  float nearZ=.35, farZ=l.p.w+1;
  float A=farZ/(farZ-nearZ);
  // 隣の標本の深度を受光面の傾きに合わせる。
  float den=dot(toP,n);
  float2 slope=float2(dot(l.m[0].xyz,n),dot(l.m[1].xyz,n));
  slope*=float2(-2,2)*A*nearZ/(dot(l.m[0].xyz,l.m[0].xyz)*max(abs(den),.001))*sign(den);
  float z=ndc.z-max(.00006,.003*A*nearZ*invZ*invZ);
  float sum=0,count=0;
  float search=min(rcp(nearZ)-invZ,1.5*invZ);
  [loop]for(int k=0;k<25;k++){
    float2 off=((k%5-2)*X+(k/5-2)*Y)*(.5*search);
    float2 t=uv+off;
    if(any(t<0)||any(t>=1))continue;
    float depth=lampSh.Load(int4(int2(t*2048),int(l.c.w),0));
    if(depth<min(z+dot(off,slope),1)){
      sum+=A*nearZ/(A-depth);
      count++;
    }
  }
  if(count==0)return lampShadow(l,p,n);
  float scale=max(rcp(sum/count)-invZ,0);
  float visibility=0;
  [loop]for(int i=0;i<48;i++){
    float a=(i+.5)/48;
    float b=((i*19)%48+.5)/48;
    float2 offset=((2*a-1)*X+(2*b-1)*Y)*scale;
    float2 t=uv+offset;
    visibility+=any(t<0)||any(t>=1)?1:lampSh.SampleCmpLevelZero(cmp,float3(t,l.c.w),min(1,z+dot(offset,slope)));
  }
  return lerp(1,visibility/48,fade);
}
// LT04 参照表は Heitz ほか Real-Time Polygonal-Light Shading with
// Linearly Transformed Cosines (2016)。地平線で切って球面上の辺を積分する。
float3 ltEdge(float3 a,float3 b) {
  float3 v=cross(a,b);
  float z=length(v);
  return v*(atan2(z, dot(a,b))/max(z,1e-7));
}
float ltIntegral(float3 C,float3 X,float3 Y,float3x3 M) {
  float3 u=mul(M,C), a=mul(M,X), b=mul(M,Y);
  float3 corners[4]={u-a-b,u+a-b,u+a+b,u-a+b};
  float3 total=0,enter=0,leave=0;
  [unroll] for(int i=0;i<4;i++){
    float3 x=corners[i],y=corners[(i+1)%4];
    if(x.z<=0 && y.z<=0) continue;
    if(x.z<=0 || y.z<=0){
      float3 h=lerp(x,y,x.z/(x.z-y.z));
      h.z=0;
      if(x.z<=0){enter=h;x=h;}else{leave=h;y=h;}
    }
    total+=ltEdge(normalize(x+1e-10),normalize(y+1e-10));
  }
  // 切り取った多角形を地平線上の辺で閉じる。開いたままでは斜光を過大評価する。
  if(dot(enter,enter)>1e-16 && dot(leave,leave)>1e-16)
    total+=ltEdge(normalize(leave),normalize(enter));
  return saturate(abs(total.z)*.159154943);
}
float3 panel(int j,float3 D,float3 N,float3 V,float rough,float metal,float3 color) {
  float nv=saturate(dot(N,V));
  float3 T=V-N*dot(N,V);
  T=normalize(dot(T,T)<1e-8?cross(N,abs(N.z)<.9?float3(0,0,1):float3(1,0,0)):T);
  float3x3 R=float3x3(T,cross(N,T),N);
  float2 uv=(float2(rough,sqrt(1-nv))*63+.5)/64;
  float4 m=ltA.SampleLevel(clampS,uv,0), amp=ltB.SampleLevel(clampS,uv,0);
  float3x3 B=float3x3(m.x,0,m.z, 0,1,0, m.y,0,m.w);
  float3 X=lt[j+2].xyz,Y=lt[j+3].xyz;
  float3 F=lerp(.04,color,metal);
  return (1-metal)*color*ltIntegral(D,X,Y,R) +
    (F*amp.x+(1-F)*amp.y)*ltIntegral(D,X,Y,mul(B,R));
}
// LT22 16×9×8の視錐台分割。主視点以外では全灯を調べる。
uint4 candidates(float3 pos){
  if(lt[549].w==0 || any(abs(cam.xyz-lt[549].xyz)>.0001)) return uint4(~0u,~0u,~0u,~0u);
  float4 h=mul(VP,float4(pos,1));
  float3 uv=float3(h.xy/max(h.w,.001)*.5+.5,(log2(max(h.w,.001))+3)*.125);
  if(any(uv<0)||any(uv>=1))return uint4(~0u,~0u,~0u,~0u);
  uint3 k=uint3(uv*float3(16,9,8));
  return asuint(lt[640+k.x+16*(k.y+9*k.z)]);
}
float3 localAreas(float3 p,float3 N,float3 V,float3 color,bool world) {
  float3 result=0;
  uint4 mask=candidates(p);
  [loop] for(int i=0;i<(int)gi.w;i++) {
    if((mask[i>>5]&(1u<<(i&31)))==0)continue;
    int j=32+4*i;
    if(lt[j].x!=3 || lt[j].y==(world?1:2)) continue;
    Lamp l=lampList[i];
    float3 D=l.p.xyz-p;
    if(dot(D,lt[j+1].xyz)>=0 || length(D)>l.p.w) continue;
    result+=l.c.rgb*panel(j,D,N,V,p4.x,p4.y,color)*areaShadow(l,j,p,N)*
      (1-smoothstep(.8,1,length(D)/l.p.w));
  }
  return result;
}
float3 lamps(float3 p, float3 S, float3 Ng, float mid, float soft, bool world) {
  float3 c = 0;
  uint4 mask=candidates(p);
  [loop] for(int group=0;group*32<(int)gi.w;group++){
    uint bits=mask[group];
    [loop] while(bits!=0){
      int i=group*32+firstbitlow(bits);
      if(i>=(int)gi.w)break;
      bits=bits&(bits-1u);
      Lamp l = lampList[i]; float3 d = l.p.xyz - p; float q = max(length(d), 1e-3); if (q >= l.p.w) continue; float f = pow(1 - q / l.p.w, 1.6), nl = dot(S, d / q), sh = lampShadow(l, p, Ng);
    int j=32+4*i;
    if(lt[j].x==3 || lt[j].y==(world?1:2)) continue;
    if(lt[j].x==2) f*=smoothstep(lt[j].w,lt[j].z,dot(-d/q,lt[j+1].xyz));
    [branch] if (l.c.w < -1.5) f *= lerp(.06, 1, lampOpen(l, p)) * (world ? lerp(.25, 1, saturate(1.6 * nl + .8)) : 1);
    c += l.c.rgb * f * (world ? .45 * lerp(.55, 1, sh) + .55 * saturate(nl) * sh : .16 + .74 * (soft > 0 ? smoothstep(mid - soft, mid + soft, nl) * smoothstep(.35, .65, sh) : saturate(nl) * sh)); }
  }
  return c * (world ? lampW.rgb : lampK.rgb); }

// ---- 写実の部品 ----
float3 skyTex(float3 d, float l) { float a = length(d.xy) < 1e-4 ? 0 : acos(clamp(dot(normalize(d.xy), normalize(sun.xy + 1e-6)), -1, 1)) / 3.14159265, e = asin(clamp(d.z, -1, 1)) / 1.5707963; return skyImg.SampleLevel(clampS, float2(a, .5 + .5 * sign(e) * sqrt(abs(e))), l).rgb; }
// 向き d から来る光。ro が大きいほど広い範囲の平均になる
float3 env(float3 d, float ro) { if (opt.w > .5) return probe.SampleLevel(lin, float3(d.x, d.z, d.y), sqrt(saturate(ro)) * 6.2).rgb; float3 u = opt.x > .5 ? skyTex(normalize(float3(d.xy, max(d.z, .02 + ro * .25))), ro * 5.5) : lerp(horizon.rgb, top.rgb, smoothstep(0, .55 + ro * .45, d.z)); return lerp(gnd.rgb, u, smoothstep(-.04 - ro * .9, .04 + ro * .9, d.z)); }
float weave(float2 g) { float2 a = abs(sin(g * 3.14159265)); return frac((floor(g.x) + floor(g.y)) * .5) > .25 ? a.x * (.55 + .45 * a.y) : a.y * (.55 + .45 * a.x); }
float2 cells(float3 p) { float3 i = floor(p), f = p - i; float a = 9, b = 9; for (int x = -1; x <= 1; x++) for (int y = -1; y <= 1; y++) for (int z = -1; z <= 1; z++) { float3 o = float3(x, y, z), d = o + .15 + .7 * float3(h31(i + o), h31(i + o + 31.7), h31(i + o + 67.3)) - f; float q = dot(d, d); if (q < a) { b = a; a = q; } else if (q < b) b = q; } return sqrt(float2(a, b)); }   // 近い2つの種までの距離
float relief2(float2 g, int k) {   // 1 平織り 2 繻子 3 綾織り 4 編み 5 革 6 打ち出し 7 石 8 木目
  if (k == 1) return weave(g); if (k == 2) return .5 * abs(sin(g.x * 3.14159265)) + .1 * weave(g * .5); if (k == 3) return abs(sin((g.x + g.y) * 3.14159265)) * (.8 + .2 * abs(sin(g.y * 6.2831853)));
  if (k == 4) { float x = frac(g.x) - .5; return sqrt(saturate(1 - pow(abs(frac(g.y + abs(x) * 1.3) - .5) * 2, 2))) * smoothstep(.5, .32, abs(x)); }
  return 0; }
float fbmFar(float3 p,float f) { float a = .5, s = 0; for (int i = 0; i < 4; i++) { s += a * lerp(.5, vn(p), saturate(1.4 - f * 2.2)); p = p * 2.03 + 17.1; f *= 2.03; a *= .5; } return s; }   // 遠くで細かい段を消す
float relief(float3 q, float3 w, int k, float2 widths) {
  if (k == 5) { float2 c = cells(q); return smoothstep(0, .28, c.y - c.x) * (1 - .35 * c.x); } if (k == 6) return vn(q); if (k == 7) return fbmFar(q,widths.x); if (k == 10) return vn(q) * .6 + vn(q * 2.3) * .4; if (k == 8) return fbmFar(q * float3(1, 1, .07),widths.y);
  return w.x * relief2(q.yz, k) + w.y * relief2(q.xz, k) + w.z * relief2(q.xy, k); }
float relief(float3 q,float3 w,int k) { return relief(q,w,k,float2(length(fwidth(q)),length(fwidth(q*float3(1,1,.07))))); }
float3 bump(float3 p, float3 N, float h) { float3 x = ddx(p), y = ddy(p), a = cross(y, N), b = cross(N, x); float d = dot(x, a); return normalize(abs(d) * N - sign(d) * (ddx(h) * a + ddy(h) * b) + N * 1e-12); }
float3 mapped(float3 p, float3 N, float2 uv, float3 t) { float3 x = ddx(p), y = ddy(p), a = cross(y, N), b = cross(N, x); float2 u = ddx(uv), v = ddy(uv); float3 T = a * u.x + b * v.x, B = a * u.y + b * v.y; float m = rsqrt(max(max(dot(T, T), dot(B, B)), 1e-20)); return normalize(T * m * t.x - B * m * t.y + N * t.z); }
// 面 N が空と地面の全体から受ける光
float3 irr(float3 N) {
  float3 u = horizon.rgb * .55 + top.rgb * .45;
  // EI11 夜間の拡散補助光。下向きの面には弱い地面反射だけを残す。
  float3 baseIrr=lerp(gnd.rgb, lerp(u, env(N, 1), .35), smoothstep(-1, .7, N.z));
  return baseIrr + lampK.w * float3(.68,.82,1) * (.7+.3*N.z);
}
// 太陽の大きさによる影のぼけ。遮る物が遠いほど広くぼける
float shadowWide(float3 p, float3 n, float off, float2 px) {
  p += sun.xyz * off + n * .004; float4 a = mul(LVP0, float4(p, 1)); if (any(abs(a.xy) > .96)) return shadowAt(p - sun.xyz * off - n * .004, n, off); float2 u = float2(a.x * .5 + .5, .5 - a.y * .5); float t0 = h21(px) * 6.28318, m = 0, k = 0, s = 0, R = opt.y;
  for (int i = 0; i < 12; i++) { float r = sqrt((i + .5) / 12) * R * 6, t = t0 + i * 2.39996; float z = shadow0.SampleLevel(clampS, u + float2(cos(t), sin(t)) * r, 0); if (z < a.z - .0003) { m += z; k++; } }
  float w = k > 0 ? clamp((a.z - m / k) * opt.z * R, 1. / 4096, R * 6) : 1. / 4096;
  for (int j = 0; j < 20; j++) { float r = sqrt((j + .5) / 20) * w, t = t0 + j * 2.39996; s += shadow0.SampleCmpLevelZero(cmp, u + float2(cos(t), sin(t)) * r, a.z - .0006 - r * .06); } return s / 20; }
// 環境の光を鏡のように返す割合（B. Karis の近似式）
float2 envPart(float ro, float nv) { float4 r = ro * float4(-1, -.0275, -.572, .022) + float4(1, .0425, 1.04, -.04); float a = min(r.x * r.x, exp2(-9.28 * nv)) * r.x + r.y; return float2(-1.04, 1.04) * a + r.zw; }
float3 lobe(float3 F0, float ro, float3 N, float3 V, float3 L) { float3 H = normalize(V + L); float a = ro * ro, a2 = a * a, nh = saturate(dot(N, H)), nl = saturate(dot(N, L)), nv = saturate(dot(N, V)) + 1e-4, d = nh * nh * (a2 - 1) + 1, D = a2 / max(3.14159 * d * d, 1e-7), G = .5 / max(nl * sqrt(nv * nv * (1 - a2) + a2) + nv * sqrt(nl * nl * (1 - a2) + a2), 1e-5); return (F0 + (1 - F0) * pow(1 - saturate(dot(V, H)), 5)) * min(D * G, 60) * nl * 3.14159; }
static float4 gInfo = 0;   // 映り込みに使う：面の向き、映る割合
float2 oct(float3 n);
// 太陽から見て、手前の面からここまでの厚み（m）で弱まる光。dens：1mあたりの濃さ
float thinLight(float3 p, float dens, float wide, float2 px) {
  float4 a = mul(LVP0, float4(p, 1)); bool near = all(abs(a.xy) < .95); if (!near) a = mul(LVP1, float4(p, 1)); if (any(abs(a.xy) > .98)) return .3; float3 r = near ? LVP0[2].xyz : LVP1[2].xyz, q = near ? LVP0[0].xyz : LVP1[0].xyz; float range = 1 / length(r), R = wide * length(q) * .5, s = 0, t0 = h21(px) * 6.28318; float2 u = float2(a.x * .5 + .5, .5 - a.y * .5);
  for (int k = 0; k < 10; k++) { float w = sqrt((k + .5) / 10) * R, t = t0 + k * 2.39996; float2 v = u + float2(cos(t), sin(t)) * w; float z = near ? shadow0.SampleLevel(clampS, v, 0) : shadow1.SampleLevel(clampS, v, 0); s += exp(-max(a.z - z, 0) * range * dens); } return s / 10; }
// 葉の茂み：面の上に、向きも傾きも違う葉を重ねる。xyz 葉の傾き、w 明るさ（葉の間は暗い）
float4 leaves(float3 p, float3 N, out float tint) {
  float3 i = floor(p), f = p - i; float top = -1; float4 r = float4(0, 0, 0, .42); tint = 0;
  for (int x = -1; x <= 1; x++) for (int y = -1; y <= 1; y++) for (int z = -1; z <= 1; z++) for (int m = 0; m < 2; m++) {
    float3 o = float3(x, y, z), c = i + o + m * 57.3, h = float3(h31(c), h31(c + 31.7), h31(c + 67.3)), k = float3(h31(c + 11.9), h31(c + 47.1), h31(c + 83.9)), d = f - o - h; if (k.z <= top || abs(dot(d, N)) > .75) continue;
    float3 A = normalize(cross(N, k - .5) + 1e-4), B = cross(N, A); float l = dot(d, A) / .62, w = dot(d, B) / .27, e = 1 - l * l; if (e <= 0 || abs(w) >= e * (1 - .35 * l)) continue;
    top = k.z; tint = h.x - .5; r = float4(B * sign(w) * .30 + (h - .5) * .9, .72 + .30 * k.z + .10 * l + .10 * smoothstep(.12, 0, abs(w))); }
  return r; }
// 立体材質。材質座標・高さは m。幅が 2〜5 画素の間で連続的に平均へ戻す。
// 勾配は分岐の外で求める。消えた帯域のノイズは読まない。
float bandWeight(float footprint, float period) {
  return 1 - smoothstep(.2, .5, footprint / period);
}
// 格子の8隅。整数で混ぜ、細かい粒が遠い座標で斜めに連なるのを防ぐ。
float4 corners(uint4 v) {
  v ^= v >> 16;
  v *= 0x9e3779b1u;
  v ^= v >> 13;
  v *= 0x85ebca77u;
  return float4(v >> 8) * (1.0 / 16777216.0);
}
float bandNoise(float3 p, float weight) {
  [branch] if (weight <= 0) return 0;
  uint3 cell = asuint((int3)floor(p));
  uint a = 73856093u, b = 19349663u, c = 83492791u;
  uint4 id = cell.x*a + cell.y*b + cell.z*c + uint4(0,a,b,a+b);
  float3 f = frac(p);
  f = f*f*(3-2*f);
  float4 xy = lerp(corners(id), corners(id+c), f.z);
  float2 y = lerp(xy.xz, xy.yw, f.x);
  return weight * (lerp(y.x, y.y, f.y) - .5);
}
struct SurfaceSample { float3 tint; float height; float rough; };
SurfaceSample solidSurface(float3 p, float px, int kind, float3 source, float3 props) {
  SurfaceSample s;
  s.tint = 1; s.height = 0; s.rough = 0;
  float3 seed = source;
  float detail = props.x;
  float body = bandWeight(px, .32);
  [branch] if (body <= 0) return s;
  float broad = bandNoise(p * 3.125 + seed, body);
  float mid = bandWeight(px, .045);
  float fine = detail * bandWeight(px, .005);
  float dust = detail * bandWeight(px, .00135);
  [branch] if (kind == 12) {
    // 木材。幹を貫く軸からの距離で年輪を決め、側面と木口をつなぐ。
    float3 q = props.z < .5 ? p : props.z < 1.5 ? p.yzx : p.zxy;
    float run = bandNoise(q * float3(3.7, 23, 23) + seed, mid);
    float sway = bandNoise(q * float3(2.5, 6, 6) - seed, bandWeight(px,.16));
    float2 axis = seed.yz * .013 + float2(.022*broad, .013*run + .042*sway);
    float radius = length(q.yz - axis);
    // 枝は幹を斜めに抜ける。太さ・位置・深さは枝ごとに変え、区画の縁では必ずゼロにする。
    float3 grid = float3(q.x - .28*q.y, q.y, q.z + .18*q.y) / float3(.38,.31,.21) + seed;
    uint3 cell = asuint((int3)floor(grid));
    float4 twig = corners(cell.x*73856093u + cell.y*19349663u + cell.z*83492791u + uint4(0,17,39,71));
    float3 off = frac(grid) - .5 - (twig.xyz-.5) * float3(.42,.20,.36);
    float knotDist = length(off.xz * float2(.23,.21)) / (.55 + .68*twig.w);
    float branchMask = (1 - smoothstep(.10,.39,abs(off.y))) * smoothstep(.08,.27,twig.w);
    float knot = (1 - smoothstep(.001,.051,knotDist)) * branchMask;
    float heart = (1 - smoothstep(.004,.013,knotDist)) * branchMask * bandWeight(px, .024);
    float pitch = props.y;
    float ring = bandWeight(px, pitch);
    // 成長の速さが変わる幅の広い縞は、細い晩材が読めない距離にも残す。
    float phase = (radius - .011 * knot) / pitch + .92 * run + seed.x;
    float year = bandNoise(float3(phase*.26, q.x*1.6, seed.y), bandWeight(px, pitch*3.8));
    phase += .73*year + .10*sin(phase*1.7);
    float late = ring * (smoothstep(-.17, .97, cos(6.2831853 * phase)) - .36);
    float fibre = bandNoise(q * float3(21, 230, 230) + seed + run + knot*2, fine);
    float pore = bandNoise(q * float3(112, 910, 910) - seed + .36*phase, dust);
    float tone = .31*broad + .38*run + .46*year - (.29+.38*year+.23*run)*late + .56*fibre + .57*pore;
    s.tint += tone * float3(.83, 1, 1.15) - float3(.49,.61,.65)*heart - .17*knot*mid;
    s.height = .00048 * run + min(.000085, pitch * .022) * late + .00038 * fibre + .00012 * pore - .0005 * heart;
    s.rough = .105 * late - .14 * fibre - .05 * ring + .10*heart;
  } else if (kind == 13) {
    // 岩。大きな節理で止まる短い亀裂、層ごとの硬さの違い、露出した鉱物。
    float chip = bandNoise(p * 22 + seed, mid);
    float flake = bandNoise(p * 66 - seed + .3*chip, bandWeight(px,.015));
    float grain = bandNoise(p * 173 - seed + .4*flake, fine);
    float grit = bandNoise(p * 820 + seed, dust);
    float fault = bandNoise(p * 6.4 - seed, bandWeight(px,.15));
    float warp = .62*broad + .14*chip + .052*flake + .018*grain;
    float sheet = dot(p,float3(3.5,-1.3,1.6)) + seed.x + warp + .32*fault;
    // 一定間隔の切れ目を避ける。境界では隣の節理までの距離が風化幅より大きい。
    float first = abs(frac(sheet) - .24 - .52*h31(float3(floor(sheet),seed.yz)));
    float crossSheet = dot(p,float3(-.84,1.5,5.2)) + seed.y + .56*fault + .07*chip - .07*flake;
    // 先に入った割れで次の割れの方向が変わる。短い割れは硬い部分を貫かない。
    float bend = .27*abs(frac(sheet+.5)-.5);
    float second = abs(frac(crossSheet+bend) - .24 - .52*h31(float3(floor(crossSheet+bend),seed.zx)));
    float dist = min(first + .023*smoothstep(.08,.32,chip+fault),
                     second + .073*smoothstep(-.13,.18,broad-.34*fault));
    float joint = (1 - smoothstep(.001,.019,dist)) * bandWeight(px,.009);
    float edge = (1 - smoothstep(.008,.086,dist)) * bandWeight(px,.036);
    float h = dot(p,float3(.21,-.13,1)) + .12*warp;
    float layer = bandNoise(float3(p.xy*4, h*52) + seed, bandWeight(px,.019));
    float vein = (1 - smoothstep(.01,.061,abs(layer+.15*grain-.21))) * bandWeight(px,.006);
    float fleck = smoothstep(.19,.44,grain+.45*grit) * fine * saturate(.47 + layer + .6*fault);
    s.tint += .58*broad + .34*chip + .35*grain + .52*grit + .22*flake - .13*edge - .49*joint;
    s.tint += float3(.24,.22,.19)*(vein+fleck) + float3(.46,.29,.12)*layer - float3(.11,.25,.4)*fault;
    s.height = .026*broad + .009*chip + .002*layer - .0021*joint - .0034*edge + .0027*flake + .001*grain + .00018*grit;
    s.rough = .14*edge - .15*layer + .09*grain - .17*fleck - .12*vein;
  } else if (kind == 14) {
    // 樹皮。幹に沿う方向に長く裂け、短い横割れで皮片が途切れる。
    float wobble = bandNoise(p * float3(17,17,8) + seed, mid);
    float3 q = p * float3(29,29,5) + seed + float3(.7,-.6,.27) * wobble + broad;
    float slit = bandNoise(q, mid);
    float rind = bandNoise(q*float3(2.83,2.83,3.3) - seed,bandWeight(px,.012));
    float crossCut = bandNoise(p * float3(11,11,19) - seed + .23*rind, mid);
    float fibre = bandNoise(p * float3(210,210,38) + 1.7*wobble + seed, fine);
    float thread = bandNoise(p * float3(850,850,210) - seed + fibre, dust);
    float gap = abs(slit + .24*rind + .11*fibre);
    float crack = (1 - smoothstep(.011, .070, gap)) * bandWeight(px, .009);
    float plate = smoothstep(.027, .18, gap) * mid;
    float split = (1 - smoothstep(.004,.066,abs(crossCut+.14*fibre))) * saturate(.34 - 1.8*slit) * bandWeight(px,.006);
    float peel = smoothstep(-.033,.131,rind+.31*fibre) * plate * (1-split);
    float fibreGap = (1-smoothstep(.001,.057,abs(rind+.18*fibre))) * plate * fine;
    float tone = .56*broad + .29*(plate-.52*mid) - .38*crack - .30*split + .53*fibre + .58*thread - .30*fibreGap;
    s.tint += float3(.87,1,1.05)*tone + float3(.21,.41,.68)*(peel-.18*mid) - float3(.14,.31,.36)*wobble;
    s.height = .012*broad + .0035*plate - .0019*crack - .0013*split + .0014*peel + .0011*fibre + .00022*thread;
    s.rough = .13*crack - .08*plate + .11*fibre - .12*peel;
  } else {
    // 地面。締まった土の塊から小粒の石が露出する。細砂は同じ構造を縮める。
    float clod = bandNoise(p * 20 - seed + broad, mid);
    float pebble = bandNoise(p * 67 + seed + clod*.6, bandWeight(px, .015));
    float sand = bandNoise(p * 226 - seed, fine);
    float speck = bandNoise(p * 790 + seed + sand, dust);
    float lump = smoothstep(.047, .33, pebble + .16*clod) * bandWeight(px,.015);
    float bed = .48*broad + .58*clod + .34*pebble + .65*sand + .83*speck;
    s.tint += bed + float3(.23,.27,.31)*lump;
    s.height = .023*broad + .011*clod + .002*lump + .0012*sand + .00024*speck;
    s.rough = -.13*lump + .09*sand;
    // 斜めの格子の内部に、粒径と色の異なる小石を置く。表面を横切る部分だけが見える。
    float visible = bandWeight(px,.024);
    [branch] if (visible > 0) {
      float3 grid = (p - 2*dot(p,float3(2,3,4))*float3(2,3,4)/29) * 23 + seed + .18*clod;
      uint3 cell = asuint((int3)floor(grid));
      float4 pick = corners(cell.x*73856093u + cell.y*19349663u + cell.z*83492791u + uint4(18,41,83,101));
      float3 d = abs(frac(grid) - .5 - .30*(pick.xyz-.5)) * (1 + .92*pick.yzx);
      float radius = .148 + .146*pick.w;
      float extent = lerp(length(d), max(d.x,max(d.y,d.z)), .54*pick.z);
      float outside = extent - radius + max(-.019,.079*pebble + .038*sand);
      float rim = (1 - smoothstep(-.035,.035,outside)) * visible;
      float stone = (1 - smoothstep(-.094,.005,outside)) * visible;
      float dome = saturate(-outside / radius) * visible;
      s.tint += float3(.65,.9,1.32)*(.85*pick.x+.20)*stone - .25*rim - .53*bed*stone;
      s.height += .0016*dome + .0013*stone - .00064*rim - .0014*lump*stone;
      s.rough -= .21*stone;
    }
  }
  s.tint = max(.12, s.tint);
  return s;
}
// 経糸と緯糸が交互に表に出る高さ。綾・繻子は浮く糸の長さを変える。
float yarn(float2 g, int pattern) {
  float2 u = sin(3.14159265 * g);
  float2 ridge = u*u;
  float over = .5 + .5 * sin(3.14159265*g.x) * sin(3.14159265*g.y);
  if (pattern == 1) over = smoothstep(-.65, .65, sin(2.0943951*(g.x - g.y)));
  if (pattern == 2) over = .9 + .1 * cos(1.256637*(g.x+2*g.y));
  if (pattern == 3) {
    float row = sin(3.14159265*g.y);
    return .5 * cos(6.2831853*g.x + 2.8*row) * (.75 + .25*row);
  }
  return lerp(ridge.x, ridge.y, over) - .5 + .35*(over-.5);
}

SurfaceSample madeSurface(float3 p, float px, float3 axes, int kind, float3 source, float3 props) {
  SurfaceSample s;
  s.tint = 1; s.height = 0; s.rough = 0;
  float3 seed = source;
  float baseTone = bandNoise(p * 8 + seed, bandWeight(px,.125));
  float patch = bandNoise(p * 51 - seed, bandWeight(px,.019));
  float fine = props.x * bandWeight(px,.003);
  float pore = bandNoise(1480*p + seed, props.x * bandWeight(px,.00068));
  if (kind == 16) {
    int pattern = (int)props.z;
    float pitch = pattern == 3 ? .0036 : pattern == 2 ? .00072 : .00115;
    float f = props.x * bandWeight(px, pitch);
    float h = 0;
    [branch] if (f > 0) {
      float3 g = p / pitch + seed + .18 * patch;
      h = f * dot(axes, float3(yarn(g.yz,pattern), yarn(g.xz,pattern), yarn(g.xy,pattern)));
    }
    float slub = bandNoise(p * float3(62,410,410) + seed, fine);
    s.tint += .13*baseTone + .09*patch + .34*h + .27*slub + .28*pore;
    s.height = pitch*.145*h + .00013*slub + .00006*pore;
    s.rough = .07*slub - .11*h;
  } else if (kind == 17) {
    // 革は粒の境界が沈み、広い折りじわとは別の周期で光が切れる。
    float grain = 0;
    [branch] if (fine > 0) {
      float fold = bandNoise(p*float3(91,139,257) - seed, fine);
      float2 d = cells(p*float3(417,370,490) + seed + .48*patch + .26*fold + .11*pore);
      grain = fine * (smoothstep(.008,.34,d.y-d.x) - .54 - .49*(d.x-.5)) * (.82+.62*fold);
    }
    float crease = (1-smoothstep(.008,.087,abs(patch + .23*baseTone))) * bandWeight(px,.006);
    s.tint += .23*baseTone + .14*patch + .21*grain - .22*crease + .23*pore;
    s.height = .000126*grain - .00024*crease + .000045*pore + .00048*patch;
    s.rough = .036 - .095*grain + .12*crease + .065*baseTone;
  } else if (kind == 18) {
    float tuft = bandNoise(p*float3(155,370,370) + seed + .7*patch, fine);
    float nap = bandNoise(p*float3(1110,2600,2600) + seed + .4*tuft, props.x * bandWeight(px,.0004));
    s.tint += .32*baseTone + .16*patch + .32*tuft + .61*pore + .66*nap;
    s.height = .000095*tuft + .000055*pore;
    s.rough = .08*patch;
  } else {
    // 同じ方向に磨いた筋。研磨方向は材質の座標軸で固定する。
    float3 q = props.z < .5 ? p : props.z < 1.5 ? p.yzx : p.zxy;
    float brush = bandNoise(q*float3(5,460,460) + seed, fine);
    float hairline = bandNoise(q*float3(26,1970,1970)-seed, props.x * bandWeight(px,.00051));
    s.tint += .10*baseTone + .06*patch + .19*brush + .25*hairline;
    s.height = .000072*brush + .000024*hairline;
    s.rough = .035*patch + .16*brush + .14*hairline;
  }
  return s;
}

// 材質座標の軸を変形後の接平面に移す。軸が面に垂直な所では異方性を弱める。
float3 fibreTangent(float3 pos, float3 q, float3 n, out float amount) {
  float u = irisB.z < .5 ? q.x : irisB.z < 1.5 ? q.y : q.z;
  float3 x = ddx(pos), y = ddy(pos);
  float3 a = cross(y,n), b = cross(n,x);
  float3 t = (ddx(u)*a + ddy(u)*b) * sign(dot(x,a));
  float len = length(t);
  amount = smoothstep(.05,.45,len / max(length(cross(ddx(q),ddy(q))) / p3.y, 1e-15));
  return t / max(len,1e-15);
}

// 研磨金属の直射反射。接線・従法線ごとに粗さを変えたGGX。環境の反射は太陽に追従させない。
float3 brushedLobe(float3 F0, float ro, float3 N, float3 V, float3 L, float3 fibre, float anisotropy) {
  float3 t = fibre - N*dot(N,fibre);
  if (anisotropy < .001 || dot(t,t) < 1e-6) return lobe(F0,ro,N,V,L);
  t = normalize(t);
  float3 b = cross(N,t), H = normalize(V + L);
  float aspect = sqrt(1-.81*anisotropy);
  float2 alpha = max(.006,ro*ro*float2(aspect,1/aspect));
  float2 h = float2(dot(H,t),dot(H,b))/alpha;
  float nh = saturate(dot(N,H)), nl = saturate(dot(N,L)), nv = saturate(dot(N,V));
  float d = dot(h,h) + nh*nh;
  float D = 1 / max(3.14159*alpha.x*alpha.y*d*d,1e-7);
  float gv = length(float3(float2(dot(t,V),dot(b,V))*alpha,nv));
  float gl = length(float3(float2(dot(t,L),dot(b,L))*alpha,nl));
  float G = .5/max(nl*gv + nv*gl,1e-5);
  return (F0 + (1-F0)*pow(1-saturate(dot(V,H)),5))*min(D*G,60)*nl*3.14159;
}

// 低い所の汚れと水分、出ている所の擦れ。色だけでなく光沢と毛羽にも反映する。
void finishSurface(float3 q, float px, int kind, float height, float3 source, uint2 packed, inout float3 color,
                   inout float rough, inout float metal, inout float fuzz, inout float wet) {
  float2 low = float2(packed & 4095u) / 4095.;
  float2 high = float2(packed >> 12) / 4095.;
  float broad = bandNoise(q*5 + source, bandWeight(px,.2));
  float fleck = bandNoise(q*85 - source, bandWeight(px,.012));
  float crest = clamp(height * (kind >= 16 && kind <= 19 ? 2300 : 140), -.5, .5);
  float wear = saturate(high.x * ( .79 + .82*crest + .49*fleck - .78*broad));
  float dirt = saturate(low.x * (.77 - .84*crest + .87*broad + .64*fleck)) * (1-.65*wear);
  float age = saturate(high.y * (.78 + .78*broad + .45*fleck));
  wet = saturate(low.y * (1 - .52*crest + .58*broad));
  if (kind == 19) {
    float oxide = smoothstep(.13,.74,age)*(1-.86*wear);
    color = lerp(color, float3(.28,.073,.022)*(.92+fleck), oxide);
    metal *= 1-oxide;
    rough = lerp(rough,.86,oxide);
  } else {
    float grey = dot(color,float3(.2126,.7152,.0722));
    color = lerp(color, grey*float3(1.12,1.06,.96)+.06, age*.8);
    color += wear * (.043 + .14*color);
    rough += age*.12;
  }
  rough = lerp(rough, kind == 19 ? .13 : .31, wear);
  color = lerp(color, float3(.103,.067,.043) * (.81+.46*fleck), dirt*.86);
  metal *= 1-dirt;
  rough = lerp(rough,.91,dirt);
  color *= 1-wet*(.49-.37*metal);
  rough = lerp(rough,.105,wet*.90);
  fuzz *= (1-.76*wear)*(1-.94*wet);
}

// 地表から下向きに雪または氷、腐植土、粘土、岩盤。模様を拡縮しても実寸の層厚は変えない。
// irisA は種と表土・下層土の厚み、irisB は微細度と被覆の厚み・露出の深さ。
// 局所的な窪み。靴の接地点と水膜で同じ場を読む。急斜面には溜めない。
float basin(float2 xy, float cut, float slope) {
  float3 q = float3(xy,film.x);
  float level = .66*vn(q*1.3) + .23*vn(q*4.8) + .11*vn(q*19);
  return (1-smoothstep(.08,.28,slope))*smoothstep(0,.06,weather.z)*
         smoothstep(-.026,.034,weather.z-level+min(.35,cut*4));
}

// spare[0] は流体範囲の左下と幅・高さ、spare[1] は格子数・粒数・氷の背面・地面変形。
StructuredBuffer<float4> flowData : register(t16);
struct FlowVertex { float4 h:SV_Position; float3 p:P; float3 field:TEXCOORD; float foam:TEXCOORD1; };
float2 flowSlope(float z) {
  uint bits=asuint(z);
  return float2(f16tof32(bits & 65535u),f16tof32(bits>>16));
}
FlowVertex VSFlow(uint id:SV_VertexID) {
  uint n=(uint)spare[1].x, cell=id/6, j=id%6;
  uint2 ij=uint2(cell%(n-1),cell/(n-1))+uint2(j==1||j==4||j==5,j==2||j==3||j==5);
  float4 state=flowData[ij.y*n+ij.x];
  FlowVertex o;
  o.p=float3(spare[0].xy+(float2(ij)+.5)*spare[0].zw/n,state.x+.00035);
  o.h=mul(VP,float4(o.p,1));
  o.field=state.yzw;
  o.foam=0;
  [branch] if(spare[3].z>0) {
    uint k=ij.y*n+ij.x;
    float2 avg=flowSlope(flowData[k-(ij.x>0?1:0)].z)+flowSlope(flowData[k+(ij.x+1<n?1:0)].z)
              +flowSlope(flowData[k-(ij.y>0?n:0)].z)+flowSlope(flowData[k+(ij.y+1<n?n:0)].z);
    o.field.yz=lerp(flowSlope(state.z),avg*.25,.52);
    o.foam=state.w;
  }
  return o;
}
// 空中の粒を速度方向に延ばす。着水後は水面の被覆率に移る。
struct CrestV { float4 h:SV_Position; float3 n:N; float3 p:P; float foam:TEXCOORD; float rim:TEXCOORD1; };
CrestV VSCrest(uint id:SV_VertexID,uint index:SV_InstanceID) {
  uint n=(uint)spare[1].x, k=n*n+2*((uint)spare[1].y+index);
  float4 parcel=flowData[k], v=flowData[k+1];
  uint cell=id/6, j=id%6;
  float u=(cell%8+float(j==1||j==4||j==5))*.785398163;
  float t=(cell/8+float(j==2||j==3||j==5))*.785398163-1.570796327;
  float3 d=float3(cos(t)*cos(u),cos(t)*sin(u),sin(t));
  float3 along=normalize(v.xyz+float3(0,0,1e-8));
  float3 side=dot(along.xy,along.xy)<1e-10 ? float3(1,0,0) : normalize(float3(-along.y,along.x,0));
  float3 a=d.y*side+d.z*cross(along,side);
  float ratio=1+min(length(v.xyz)*.47,1.14);
  float r=parcel.w*rsqrt(ratio);
  CrestV o;
  o.p=parcel.xyz+r*(along*d.x*ratio+a);
  o.n=normalize(along*d.x/ratio+a);
  o.h=mul(VP,float4(o.p,1));
  o.foam=saturate(v.w);
  o.rim=0;
  return o;
}
CrestV VSSheet(uint id:SV_VertexID) {
  uint k=(uint)spare[3].x+2*id;
  float4 p=flowData[k];
  CrestV o;
  o.p=p.xyz;
  o.h=mul(VP,float4(o.p,1));
  o.n=flowData[k+1].xyz;
  o.foam=-p.w;
  o.rim=flowData[k+1].w;
  return o;
}
// 一滴を画面に正対する四角形で描く。水しぶきの初速は靴の縁から外向き。
struct Drop { float4 pos:SV_Position; float2 uv:TEXCOORD; float a:COLOR; };
Drop VSDrop(uint vertex:SV_VertexID, uint id:SV_InstanceID) {
  Drop o = (Drop)0;
  o.pos = float4(0,0,-1,1);
  float2 uv = float2(vertex==1 || vertex==4 || vertex==5, vertex==2 || vertex==3 || vertex==5)*2-1;
  float3 pos, tail;
  float radius, fade;
  uint simulated=(uint)spare[1].y;
  bool rain = id >= simulated && id-simulated < (uint)weather.y;
  [branch] if (id<simulated) {
    uint n=(uint)spare[1].x, start=n*n+2*id;
    float4 droplet=flowData[start], velocity=flowData[start+1];
    rain=velocity.w<.5;
    pos=droplet.xyz; radius=droplet.w;
    tail=velocity.xyz*(rain ? .004 : .002);
    if (rain) {
      // 雨筋を落下方向と逆に伸ばして、衝突面を突き抜けないようにする。
      pos-=tail;
    }
    fade=rain ? .48 : .92;
  } else if (rain) {
    // 世界に固定した周期格子。カメラ近傍のセルのみ繰り返す。
    float3 key = float3(id,film.x,31);
    float3 rnd = float3(h31(key),h31(key+42),h31(key+77));
    float3 velocity = float3(1.8*wind.xy*wind.z,-7-3*rnd.x);
    float3 span = float3(20,20,12);
    float3 rel = (frac(rnd + (velocity*sky.w-cam.xyz)/span+.5)-.5)*span;
    fade = .38*(1-smoothstep(7,10,length(rel.xy)))*(1-smoothstep(5,6,abs(rel.z)));
    pos = cam.xyz+rel;
    tail = velocity*.005;
    radius = .00095;
  } else {
    if (look.x!=1) return o;
    uint k = id-simulated-(uint)weather.y;
    Contact c = steps[k/32];
    float t = c.state.z;
    if (t > .45 || c.state.w <= 0) return o;
    float wet = basin(c.sole.xy,c.ground.y,c.ground.z);
    if (wet <= .01) return o;
    float3 key = float3(c.sole.xy*41,k%32);
    float angle = (k%32+h31(key))* .19634954;
    float2 d = float2(sin(angle),cos(angle));
    float2 dir = float2(sin(c.sole.z),cos(c.sole.z));
    float2 rim = float2(dir.y,-dir.x)*d.x*c.state.x + dir*d.y*c.sole.w;
    float3 v = float3(d*(.34+1.13*h31(key+8)),.62+1.46*h31(key+4));
    pos = float3(c.sole.xy+.48*rim,c.ground.x+.004) + t*v;
    pos.z -= 4.905*t*t;
    if (pos.z < c.ground.x) return o;
    fade = wet*c.state.w*film.y*(1-smoothstep(.32,.45,t));
    tail = (v-float3(0,0,9.81*t))*.003;
    radius = .0017+.0039*h31(key+16);
  }
  float4 center = mul(VP,float4(pos,1));
  if (center.w <= 0) return o;
  if (rain) {
    // 視線に近い雨筋が画面を横切らないよう、投影後の長さと幅も制限する。
    fade *= smoothstep(.32,1.1,center.w);
    if (fade < .001) return o;
  }
  float4 end = mul(VP,float4(pos+tail,1));
  float2 axis = (end.xy-center.xy*(end.w/center.w))*size.xy;
  float len = length(axis);
  axis = len>1e-6 ? axis/len : float2(0,1);
  float r = max(.85*center.w,2*radius/max(size.z,1e-8));
  if (rain) {
    len = min(len,.032*size.y*center.w);
    r = min(r,1.55*center.w);
  }
  center.xy += (axis*uv.y*(r+len) + float2(axis.y,-axis.x)*uv.x*r)/size.xy;
  o.pos = center; o.uv = uv; o.a = fade;
  return o;
}
float4 PSDrop(Drop i):SV_Target {
  float d = dot(i.uv,i.uv);
  float glint = 1-smoothstep(.01,.28,dot(i.uv+.31,i.uv+.31));
  float3 light = lerp(horizon.rgb,sunCol.rgb*saturate(sun.w*.4),.42);
  return float4(light*(.62+.49*d+glint*1.6),i.a*(1-smoothstep(.46,1,d)));
}

// 雨の着水で生じる短い同心円。各セルの半径を内側に収める。
float2 rainWave(float2 xy, float px) {
  float2 q = xy*2.3;
  float3 key = float3(floor(q),film.x);
  float phase = sky.w*1.72+h31(key);
  key.z += floor(phase);
  float t = frac(phase);
  float2 d = frac(q)-.5+.3*(float2(h31(key+7),h31(key+13))-.5);
  float r = length(d), u = r-.28*t;
  float w = smoothstep(0,.1,t)*(1-t)*exp(-300*u*u)*sin(97*u);
  return d/max(r,.001)*w*.11*step(h31(key+3),weather.w)*bandWeight(px,.022);
}

// 靴底のへこみと波紋は別々の時間で減衰。重なった跡で地面を二重に削らない。
float contactField(float2 xy, float px, out float2 ripple) {
  float depth = 0;
  ripple = 0;
  [loop] for (int j=0; j<(int)weather.x; j++) {
    Contact c = steps[j];
    float2 d = xy-c.sole.xy;
    float t = c.state.z;
    if (max(abs(d.x),abs(d.y)) > (t<1.25 ? .96 : .3)) continue;
    if (weather.z>0 && t<1.25 && c.ground.w>0) {
      float r = length(d);
      float u = r-.066-t*.64;
      float w = sin(u*69)*exp(-108*u*u)*(1-smoothstep(.12,1.25,t));
      ripple += d/max(.001,r)*w*.146*c.state.w*basin(c.sole.xy,c.ground.y,c.ground.z);
    }
    float2 f = float2(sin(c.sole.z),cos(c.sole.z));
    float2 a = 2*float2(dot(d,float2(f.y,-f.x)), dot(d,f))/max(.001,float2(c.state.x,c.sole.w));
    a.x /= max(.45,1+.18*a.y-.30*exp(-pow(abs(a.y+.24)/.24,2)));
    float edge = clamp(px/max(.001,c.state.x),.05,.4);
    float inside = 1-smoothstep(.78-edge,1+edge,length(a));
    float tread = .92+.08*sin(a.y*34)*bandWeight(px,.019);
    depth = max(depth,c.state.y*inside*c.state.w*tread);
  }
  return depth;
}

SurfaceSample terrainSurface(float3 q, float px, int kind, float3 source, float3 props, float rate, out float thickness) {
  SurfaceSample s;
  float3 seed = source.x * float3(1,2.47,7.59);
  float depth = max(0, props.z - q.z / rate);
  q.z = -depth * rate;
  // 界面は xy だけから決め、深く掘るほど上の層が再び現れる現象を防ぐ。
  float3 land = float3(.8*q.x+.6*q.y,.8*q.y-.6*q.x,0);
  float bed = bandNoise(land*3.4 + seed, bandWeight(px,.29));
  float stratum = bandNoise(land*16 - seed + bed, bandWeight(px,.062));
  float3 grain = q - 2*dot(q,float3(2,-3,4))*float3(2,-3,4)/29;
  float clod = bandNoise(grain*19 - seed + bed, bandWeight(px,.053));
  float gravel = bandNoise(grain.yzx*63 + seed + clod*.73, bandWeight(px,.016));
  float sand = bandNoise(q*148 - seed + gravel*.6, props.x * bandWeight(px,.0068));
  float dust = bandNoise(grain*640 + seed, props.x * bandWeight(px,.00156));

  // 界面のうねりは層厚に比例。薄い層で上下が逆転しないよう各層を正の厚みで累積する。
  float edge = clamp(px*.66/rate,.001,.006);
  float cover = kind == 20 ? 0 : props.y * (1+.26*bed+.1*stratum);
  thickness = max(0,cover-depth);
  float top = cover + source.y*(1+.44*bed+.24*stratum);
  float deep = top + source.z*(1-.32*bed+.12*stratum);
  float clay = smoothstep(top-edge,top+edge,depth);
  float rock = smoothstep(deep-edge,deep+edge,depth);
  float stone = smoothstep(.29,.43,gravel+.23*clod+.22*sand);
  float vein = bandNoise(float3(q.xy*6, q.z*65+2*bed+clod) + seed, bandWeight(px,.015));
  float3 soil = lerp(float3(.115,.058,.025),float3(.34,.14,.065),clay);
  soil = lerp(soil,float3(.22,.17,.135),stone*.68);
  float3 baseRock = float3(.186,.191,.196)*(1+.64*vein+.35*gravel);
  s.tint = lerp(soil,baseRock,rock)*max(.26,1+.57*bed+.89*clod+.62*gravel+.68*sand+.55*dust);
  s.height = .005*clod + .0028*gravel + .001*sand + .00038*dust
           + lerp(.0018*stone, .002*vein, rock);
  s.rough = .89-.15*stone-.17*rock+.11*gravel;
  [branch] if (cover > 0 && depth < cover+edge) {
    float compaction = saturate(depth / cover);
    float mask = 1-smoothstep(cover-min(edge,cover),cover+edge,depth);
    float3 frost;
    float h, r;
    if (kind == 21) {
      float drift = bandNoise(q*float3(4,26,7)+seed+2*bed,bandWeight(px,.038));
      frost = lerp(float3(.84,.90,.98),float3(.37,.55,.70),compaction)
            * (1+.13*bed+.095*drift+.09*gravel+.14*sand+.18*dust);
      h = .005*bed+.0013*drift+.0008*gravel+.00068*sand+.00032*dust;
      r = .78-.34*compaction+.14*sand;
    } else {
      // 氷の散乱色。斜めに走る割れと短い枝。白濁した所に気泡を重ねる。
      float seam = dot(q,float3(1.83,-1.26,1.1))+seed.x+.13*bed+.032*clod+.009*gravel;
      float lineDist = abs(frac(seam) - .25 - .5*h31(float3(floor(seam),seed.yz)));
      float branchDist = abs(frac(dot(q,float3(2.3,4.4,.4))+seed.y+.18*bed+.04*stratum+lineDist*.75)-.5);
      float crack = (1-smoothstep(.0005,.004+px*1.5,lineDist))*bandWeight(px,.012)
                  + (1-smoothstep(.001,.011+px*2,branchDist))*saturate(.55-2*bed-3*lineDist)*bandWeight(px,.007);
      float bubbles = smoothstep(.25,.39,sand+.34*gravel);
      float cloud = saturate(.31+.65*bed+.26*clod+.18*gravel+.38*bubbles+.18*sand);
      frost = lerp(float3(.045,.137,.185),float3(.43,.64,.70),cloud);
      frost = lerp(frost,float3(.79,.92,.97),saturate(crack*.77));
      h = .0025*bed+.00045*clod+.00017*gravel-.00022*crack+.000052*dust;
      r = .1+.23*cloud+.15*crack;
    }
    s.tint = lerp(s.tint, frost, mask);
    s.height = lerp(s.height, h, mask);
    s.rough = lerp(s.rough, r, mask);
  }
  return s;
}

// 氷を描く前に保存した不透明物の色と奥行き。屈折した光線と最初に交わる面を探す。
Texture2D iceColor : register(t16);
Texture2D<float> iceZ : register(t17);
Texture2D iceAbove : register(t18);
Texture2D<float> iceAboveZ : register(t19);
// 氷中の線分と不透明な三角形の交点。境界箱に当たらなければ子の列を飛ばす。
StructuredBuffer<float4> iceTree : register(t20);
struct IceHit { float t; uint id; float2 uv; };
IceHit iceTrace(float3 p,float3 dir,float path,bool shadow) {
  IceHit best={path,0,float2(0,0)};
  float3 inv=(step(0,dir)*2-1)/max(abs(dir),1e-8);
  uint row=0;
  [loop] while (row<(uint)spare[3].y) {
    float4 lo=iceTree[row], hi=iceTree[row+1];
    float3 a=(lo.xyz-p)*inv, b=(hi.xyz-p)*inv;
    float3 nearT=min(a,b), farT=max(a,b);
    if(max(.0003,max(nearT.x,max(nearT.y,nearT.z)))>min(best.t,min(farT.x,min(farT.y,farT.z)))) {
      row=(uint)lo.w; continue;
    }
    row+=2;
    [loop] for(uint j=0;j<(uint)hi.w;j++,row+=6) {
      float4 origin=iceTree[row];
      float3 u=iceTree[row+1].xyz, v=iceTree[row+2].xyz;
      float3 h=cross(dir,v), q=p-origin.xyz, r=cross(q,u);
      float det=dot(u,h);
      if(abs(det)<1e-10) continue;
      float3 bary=float3(dot(q,h),dot(dir,r),dot(v,r))/det;
      if(min(bary.x,bary.y)<0 || bary.x+bary.y>1 || bary.z<=.0003 || bary.z>=best.t) continue;
      uint flags=(uint)iceTree[row+1].w;
      if (shadow) {
        if ((flags&2)==0) continue;
      } else {
        if ((flags&1)==0 || ((flags&64)==0 && det<0)) continue;
        if(any(abs((p+dir*bary.z).xy-spare[2].xy)>spare[2].w*.5)) continue;
      }
      best.t=bary.z; best.id=row; best.uv=bary.xy;
      if (shadow) return best;
    }
  }
  return best;
}
float3 unoct(float2 e);
float2 icePair(float value) {
  uint bits=(uint)value;
  return float2(bits&4095,bits>>12)/4095.;
}
// 木の末尾からの相対位置。画像は1行4画素、1画素のRGBを24ビットの整数にする。
float4 iceData(uint index) { return iceTree[(uint)spare[3].y+index]; }
float3 icePixel(uint offset,uint width,uint x,uint y,bool color) {
  uint index=y*width+x;
  uint code=(uint)iceData(offset+(index>>2))[index&3];
  float3 rgb=float3(code&255,(code>>8)&255,code>>16)/255.;
  if (color) rgb=rgb<=.04045 ? rgb/12.92 : pow((rgb+.055)/1.055,2.4);
  return rgb;
}
float3 iceImage(uint index,float2 uv,float2 du,float2 dv,bool color) {
  float4 desc=iceData(index);
  float px=max(length(du*desc.xy),length(dv*desc.xy));
  uint level=(uint)min(desc.w,floor(.5+log2(max(1,px))));
  uint3 dims=(uint3)iceData(index+level).xyz;
  float2 xy=frac(uv)*dims.xy-.5;
  uint2 a=(uint2)(floor(xy)+dims.xy)%dims.xy;
  uint2 b=(a+1)%dims.xy;
  float2 f=frac(xy);
  return lerp(lerp(icePixel(dims.z,dims.x,a.x,a.y,color),icePixel(dims.z,dims.x,b.x,a.y,color),f.x),
              lerp(icePixel(dims.z,dims.x,a.x,b.y,color),icePixel(dims.z,dims.x,b.x,b.y,color),f.x),f.y);
}
void iceSurface(uint k,float3 w,float3 Ng,float metres,inout float3 tint,inout float3 N,
                inout float ro,inout float mt,inout float emit) {
  uint index=(uint)iceTree[k].w;
  float4 first=iceData(index);
  float3 a=first.xyz,b=iceData(index+1).xyz,c=iceData(index+2).xyz;
  uint m=(uint)first.w;
  float4 desc=iceData(m),A=iceData(m+1),B=iceData(m+2);
  int kind=(int)desc.x;
  emit=desc.w;
  float3 X=iceTree[k+1].xyz,Y=iceTree[k+2].xyz,T=normalize(X),S=cross(Ng,T);
  // 画面外では隣の画素が同じ面を指すとは限らない。面の2辺から座標の勾配を解く。
  float3 q=a*w.x+b*w.y+c*w.z;
  float3 du=(b-a)/max(1e-9,length(X));
  float3 dv=(c-a-dot(Y,T)*du)/dot(Y,S);
  float stepM=max(.00004,metres);
  [branch] if (kind<12) {
    float2 x=du.xy*stepM,y=dv.xy*stepM;
    if (A.x>0) tint*=iceImage((uint)A.x,q.xy,x,y,true);
    if (A.y>0) {
      float3 n=iceImage((uint)A.y,q.xy,x,y,false)*2-1;
      float3 t=T*du.x+S*dv.x,r=T*du.y+S*dv.y;
      float f=rsqrt(max(1e-12,max(dot(t,t),dot(r,r))));
      N=normalize((t*n.x-r*n.y)*f+N*n.z);
    }
    if (A.z>0) {
      float3 ormValue=iceImage((uint)A.z,q.xy,x,y,false);
      ro*=ormValue.g; mt*=ormValue.b; tint*=lerp(1,ormValue.r,.7);
    }
    if (B.w>0) tint=lerp(tint,B.rgb,B.w*smoothstep(.4,.62,fbm((iceTree[k].xyz+w.y*X+w.z*Y)*A.w,4)));
    if (kind==0) return;
    // 画像のUVと異なり旧式の凹凸は位置を基準にする。
    q=iceTree[k].xyz+w.y*X+w.z*Y; du=T; dv=S;
  }
  float3 axes=abs(cross(du,dv));
  axes/=max(1e-12,max(axes.x,max(axes.y,axes.z)));
  axes=axes*axes*axes*axes; axes/=max(1e-12,dot(axes,1));
  float rate=desc.y, px=stepM*max(length(du),length(dv))*rate;
  float3 heights=0;
  float wet=0,fuzz=0;
  // 交点と面内2方向の高低差を実寸に戻す。分岐の外で ddx/ddy を仮定しない。
  [loop] for (int j=0;j<(desc.z>0?3:1);++j) {
    float3 value=(q+(j==1?du:j==2?dv:0)*stepM)*rate;
    SurfaceSample matSample;
    [branch] if (kind<12) {
      float f=saturate(1.15-px*(kind==7 || kind==8 ? 0:2.1));
      float h=relief(value,axes,kind,float2(px,px));
      matSample.tint=kind<6?lerp(1,.72+.38*h,f*.6):1;
      matSample.rough=0; matSample.height=(h-.5)*f;
    } else if (kind<16) matSample=solidSurface(value,px,kind,A.xyz,B.xyz);
    else if (kind<20) matSample=madeSurface(value,px,axes,kind,A.xyz,B.xyz);
    else { float layer; matSample=terrainSurface(value,px,kind,A.xyz,B.xyz,rate,layer); }
    if (j==0) heights.x=matSample.height;
    else if (j==1) heights.y=matSample.height;
    else heights.z=matSample.height;
    if (!j) {
      if (kind>=20) { tint=matSample.tint; ro=matSample.rough; }
      else { tint*=matSample.tint; ro+=matSample.rough; }
      if (kind>=12 && A.w+B.w>0) finishSurface(value,px,kind,matSample.height,A.xyz,
          uint2(A.w,B.w),tint,ro,mt,fuzz,wet);
    }
  }
  float2 slope=(heights.yz-heights.x)*desc.z*(1-.53*wet)/stepM;
  if (kind>=12) slope/=rate;
  N=normalize(N-T*slope.x-S*slope.y);
}
float3 iceGeometry(float3 p,float3 face,float3 dir,IceHit hit,uint flags,float metres) {
  uint k=hit.id;
  float4 a=iceTree[k+3],b=iceTree[k+4],c=iceTree[k+5];
  float3 w=float3(1-hit.uv.x-hit.uv.y,hit.uv);
  float3 tint=max(0,w.x*a.xyz+w.y*b.xyz+w.z*c.xyz);
  float emit=iceTree[k].w;
  float3 P=p+hit.t*dir,V=-dir;
  float3 Ng=normalize(cross(iceTree[k+1].xyz,iceTree[k+2].xyz));
  float3 N=w.x*unoct(icePair(a.w))+w.y*unoct(icePair(b.w))+w.z*unoct(icePair(c.w));
  N=dot(N,N)<1e-10 ? Ng : normalize(N);
  if (dot(Ng,V)<0) { Ng=-Ng; if ((flags&8)==0) N=-N; }
  float2 material=icePair(iceTree[k+2].w);
  float ro=max(.05,material.x),mt=material.y;
  [branch] if ((flags&16)!=0) iceSurface(k,w,Ng,metres,tint,N,ro,mt,emit);
  if ((flags&4)!=0) return tint*(1+emit);
  ro=clamp(ro,.05,1); mt=saturate(mt);
  if ((flags&32)!=0 && emit<=0 && gi.w>0) tint=min(6,tint*(1+lamps(P,N,Ng,0,0,true)));
  float3 F0=lerp(.04,tint,mt),dif=tint*(1-mt);
  float2 e=envPart(ro,saturate(dot(N,V))+.001);
  float3 more=1+F0*(1/max(e.x+e.y,.05)-1);
  float3 color=tint*emit+dif*irr(N)+env(reflect(dir,N),ro)*(F0*e.x+e.y)*more;
  // 地表の影の絵は氷自体が光を遮っている。交点から氷内と空気中の2区間を直接調べる。
  [branch] if (sun.w>0 && dot(sun.xyz,face)>0) {
    float3 L=-refract(-sun.xyz,face,1/max(film.w,1));
    float nl=saturate(dot(N,L));
    float dist=dot(p-P,face)/max(.001,dot(L,face));
    [branch] if (nl>0 && iceTrace(P+Ng*.0002,L,dist,true).id==0) {
      float3 exitP=P+L*dist;
      [branch] if (iceTrace(exitP,sun.xyz,spare[2].w,true).id==0) {
        float3 direct=sunCol.rgb*sun.w*.42*exp(-dist*float3(3.8,1.64,.88));
        color+=direct*(dif*nl+lobe(F0,ro,N,V,L)*more);
      }
    }
  }
  if ((flags&32)!=0) color=lerp(horizon.rgb,color,exp(-distance(cam.xyz,P)*sky.z/110));
  return color;
}
float4 iceObject(float3 p, float3 face, float3 dir, float path, float metres) {
  float4 a=mul(VP,float4(p,1)), b=mul(VP,float4(dir*path,0));
  float2 dims=size.xy*size.w;
  float2 span=((a.xy+b.xy)/max(.001,a.w+b.w)-a.xy/a.w)*dims*.5;
  int count=clamp((int)ceil(length(span)*.38),3,28);
  float tolerance=.002+path/(12*count), gap=1e6;
  float lo=0, hi=1, hitZ=0;
  float2 hit=0;
  bool found=false, topHit=false;
  [loop] for (int j=1; j<=count+4; ++j) {
    float t=found ? (lo+hi)*.5 : (float)j/count;
    float4 q=a+t*b;
    float2 uv=q.xy/q.w*float2(.5,-.5)+.5;
    bool outside=any(uv<0) || any(uv>=1) || q.w<=0;
    bool valid=false;
    float3 ray=p+dir*(path*t);
    [branch] if (outside) {
      if (spare[2].w<=0) break;
      uv=(ray.xy-spare[2].xy)*float2(1,-1)/spare[2].w+.5;
      if (any(uv<0)||any(uv>=1)) break;
      float z=iceAboveZ.SampleLevel(clampS,uv,0);
      float height=spare[2].z+(.5-z)*128;
      float below=dot(p-float3(ray.xy,height),face);
      valid=z<1 && height>=ray.z && below>.0003 && below<=-path*dot(dir,face)+.001;
      if (valid) { gap=height-ray.z; hitZ=height; }
    } else {
      float z=iceZ.Load(int3(uv*dims,0));
      if (z>0 && z<=q.z/q.w && z<1) {
        float4 h=mul(IVP,float4(q.xy/q.w,z,1));
        float below=dot(p-h.xyz/h.w,face);
        valid=below>.0003 && below<=-path*dot(dir,face)+.001;
        if (valid) { gap=length(h.xyz/h.w-ray); hitZ=z; }
      }
    }
    if (valid) {
      hi=t; hit=uv; topHit=outside;
      if (!found) { found=true; count=j; }
    } else lo=t;
  }
  // 背景から物の輪郭へ跨いだだけの場合は二分後も光線と面が離れたまま。
  found=found && gap<=tolerance;
  float distanceInIce=path*hi;
  float3 col=topHit ? iceAbove.SampleLevel(clampS,hit,0).rgb : iceColor.SampleLevel(clampS,hit,0).rgb;
  [branch] if (spare[3].y>0) {
    IceHit geom=iceTrace(p,dir,path,false);
    // 輪郭の外側では、丸めた画素の奥行きだけが当たることがある。
    // その画素に写った面自体が木に含まれる場合だけ、実際の屈折線の結果を優先する。
    [branch] if (found && (geom.id==0 || geom.t>distanceInIce+tolerance)) {
      float3 sampleP,approach;
      if (topHit) {
        sampleP=float3(spare[2].xy+(hit-.5)*float2(1,-1)*spare[2].w,hitZ);
        approach=float3(0,0,-1);
      } else {
        float2 pixel=(floor(hit*dims)+.5)/dims;
        float4 q=mul(IVP,float4((pixel-.5)*float2(2,-2),hitZ,1));
        sampleP=q.xyz/q.w;
        approach=normalize(sampleP-cam.xyz);
      }
      if (iceTrace(sampleP-approach*.0015,approach,.003,false).id!=0) found=false;
    }
    // 同じ面なら画面の内外とも屈折した視線で照明し、手前の動く物は残す。
    [branch] if (geom.id!=0 && (!found || geom.t<=distanceInIce+tolerance)) {
      uint flags=(uint)iceTree[geom.id+1].w;
      col=iceGeometry(p,face,dir,geom,flags,metres);
      distanceInIce=geom.t; found=true;
    }
  }
  if(!found) return 0;
  float3 trans=exp(-distanceInIce*float3(3.8,1.64,.88));
  return float4(col*trans+float3(.036,.135,.19)*(1-trans),1);
}

// 同じ物質を照明前に評価する。height は変位換算の m。
float solidPBR(VO i, int kind, inout float3 b, inout float3 N, inout float ro,
               inout float mt, inout float fuzz, inout float wet, inout float3 fibre, inout float align,
               bool scene, out float4 throughIce) {
  throughIce=0;
  float3 q = float3(i.uv, i.c.a) * p3.y;
  float footprint = max(length(ddx(q)), length(ddy(q)));
  SurfaceSample s;
  float printDepth = 0, layer = 0, pool = 0;
  float2 ripple = 0;
  float metres = footprint/p3.y;
  bool groundFX = scene && kind >= 20 && p4.z < 0;
  [branch] if (kind < 16) s = solidSurface(q, footprint, kind, irisA.xyz, irisB.xyz);
  else if (kind >= 20) {
    if (groundFX && weather.x>0) {
      printDepth = contactField(i.p.xy,metres,ripple);
      if (spare[1].w==0) q.z -= printDepth*p3.y;
    }
    s = terrainSurface(q, footprint, kind, irisA.xyz,irisB.xyz,p3.y,layer);
  }
  else {
    float3 axes = abs(cross(ddx(q),ddy(q)));
    axes /= max(max(axes.x, axes.y), max(axes.z, 1e-16));
    axes = axes*axes*axes*axes;
    axes /= max(dot(axes,1), 1e-12);
    s = madeSurface(q, footprint, axes, kind, irisA.xyz, irisB.xyz);
    if (kind >= 18) fibre = fibreTangent(i.p,q,N,align);
  }
  if (kind >= 20) { b = s.tint; ro = s.rough; }
  else { b *= s.tint; ro += s.rough; }
  if (base.a + noiseCol.a > 0) finishSurface(q,footprint,kind,s.height,irisA.xyz,uint2(base.a,noiseCol.a),b,ro,mt,fuzz,wet);
  if (printDepth>0) {
    float pressure = saturate(printDepth/.032);
    b *= 1-pressure*float3(.44,.36,.27);
    ro *= 1-.26*pressure;
  }
  [branch] if (groundFX && weather.z>0) {
    float slope = length(N.xy)/max(.01,N.z);
    pool = basin(i.p.xy,-i.c.a+printDepth*.42,slope);
    float damp = max(pool,basin(i.p.xy,-i.c.a+.027,slope));
    b *= lerp(1,float3(.46,.53,.63),damp);
    ro = lerp(ro,.39*ro,damp);
    ro = lerp(ro,.065,pool);
    if (weather.w>0) ripple += rainWave(i.p.xy,metres);
  }
  ro = clamp(ro,.06,1);
  b = max(0,b);
  float height = s.height * (1-.53*wet) * p3.z / p3.y - min(printDepth,.028)*(spare[1].w>0 ? .06 : .56);
  float3 face = N;
  N = bump(i.p, N, height);
  [branch] if (groundFX && kind==22 && film.z>0 && layer>0) {
    // 光路を地表から氷底まで追う。表面の割れや気泡は散乱として残す。
    float3 V = normalize(cam.xyz-i.p);
    float3 dir = refract(-V,normalize(lerp(face,N,.42)),1/max(film.w,1));
    float path = layer/max(.09,-dot(dir,face));
    float3 hit = float3(q.xy + dir.xy*(path*p3.y),irisB.z*p3.y);
    float unused;
    SurfaceSample below = terrainSurface(hit,footprint,20,irisA.xyz,irisB.xyz,p3.y,unused);
    float3 transmit = exp(-path*float3(4.8,1.85,.94));
    float clear = film.z*smoothstep(0,.006,layer)*(1-smoothstep(.25,.89,b.g)*.93);
    float fresnel = pow(1-saturate(dot(face,V)),5);
    if (spare[1].z>0) {
      throughIce=iceObject(i.p,face,dir,path,metres);
      throughIce.a*=clear*(1-fresnel);
    }
    b = lerp(b,below.tint*transmit + float3(.038,.165,.237)*(1-transmit),clear)*(1-clear*fresnel);
    ro = lerp(ro,.079,clear);
  }
  if (pool>0) N = normalize(lerp(N,normalize(float3(ripple,1)),pool));
  return height;
}

// LT17〜19。材質の追加指定は通常の陰影と独立に登録する。
cbuffer OpticalMaterial : register(b9) {
  float4 strand; // 強さ、回転、粗さ、世界軸を優先するか
  float4 axis;
  float4 epidermis; // RGBの減衰距離と厚み
  float4 dermis;
}
Texture2D<float> causticMap : register(t31);
float3 tangentAt(VO i,float3 N) {
  float3 t=ddx(i.p)*ddy(i.uv.y)-ddy(i.p)*ddx(i.uv.y);
  if(strand.w>0 || dot(t,t)<1e-18) t=axis.xyz;
  t-=N*dot(t,N);
  if(dot(t,t)<1e-18)t=cross(N,abs(N.z)<.9?float3(0,0,1):float3(0,1,0));
  t=normalize(t);
  return t*cos(strand.y)+cross(N,t)*sin(strand.y);
}
float3 scatterLayers(float3 baseColor,float3 albedo,float3 ambientLight,float3 light,float nl,float shadow) {
  // 浅層と深層の光路長を分け、各波長の減衰と回り込みを近似する。
  float3 topT=exp(-epidermis.w/max(epidermis.rgb,1e-5));
  float3 bottomT=exp(-dermis.w/max(dermis.rgb,1e-5));
  float3 wrap=(1-topT)*saturate((nl+.20)/1.20)+topT*(1-bottomT)*saturate((nl+.6)/1.6);
  float3 transmitted=topT*bottomT*saturate(-nl);
  return lerp(baseColor,albedo*(ambientLight+light*(wrap*shadow+transmitted)),axis.w);
}
// MC37. The two image rectangles in each texture retain their original texels.
// Wrap each of the four taps within its own rectangle, including the shared border.
int mcIndex(int x,int n,uint mode) {
  if(mode==1) return clamp(x,0,n-1);
  int period = mode==2 ? n*2:n;
  int t = ((x%period)+period)%period;
  return t<n?t:period-1-t;
}
int3 mcCoord(int2 xy,int2 extent,int row,uint mode) {
  return int3(mcIndex(xy.x,extent.x,mode&3),row+mcIndex(xy.y,extent.y,(mode>>2)&3),0);
}
float4 mcRead(Texture2D img,float2 uv,int2 extent,int row,uint mode) {
  extent=max(int2(1,1),extent);
  float2 p=uv*extent;
  if(mode&16) return img.Load(mcCoord((int2)floor(p),extent,row,mode));
  int2 xy=(int2)floor(p-.5);
  float2 a=frac(p-.5);
  float4 x=lerp(img.Load(mcCoord(xy,extent,row,mode)),img.Load(mcCoord(xy+int2(1,0),extent,row,mode)),a.x);
  float4 y=lerp(img.Load(mcCoord(xy+int2(0,1),extent,row,mode)),img.Load(mcCoord(xy+1,extent,row,mode)),a.x);
  return lerp(x,y,a.y);
}
// R25 ぬれた面をおおう水の膜 0〜1。いちどに全部は光らず、低い所の水の残りのようにむらになる
float wetCoat(VO i) {
  if (p2.x >= 4 || i.mcB.x <= 0) return 0;
  float w = saturate(i.mcB.x);
  return w * lerp(.35, 1, smoothstep(.36, .60, fbm(i.p * 1.9, 3) + .24 * (w - .5)));
}
float3 real(float3 b, VO i, float3 N, float3 Ng, float3 V, int role, float2 px, int kind, int lite) { bool plain = lite > 0;
  float fuzz = p4.w, wet = 0, align = 0;
  float3 fibre = 0, bare = N;
  float ro = p4.x, mt = p4.y; float hs = 0;
  if(!plain && p2.x>=4) {
    uint mw,mh;
    if(p3.w>=2) {
      orm.GetDimensions(mw,mh);
      float3 rm=mcRead(orm,i.mcA.zw,(int2)irisB.xy,0,(uint)noiseCol.a>>10).rgb;
      float oc=mcRead(orm,i.mcB.xy,int2(irisB.z,(int)mh-(int)irisB.y),(int)irisB.y,(uint)p3.z).r;
      ro*=rm.g; mt*=rm.b; b*=lerp(1,oc,irisA.z);
    }
    if(fmod(p3.w,2)>=1) {
      nrm.GetDimensions(mw,mh);
      float3 tn=mcRead(nrm,i.mcA.xy,int2(mw,mh),0,(uint)noiseCol.a>>5).xyz*2-1;
      N=mapped(i.p,N,i.mcA.xy,normalize(float3(tn.xy*p4.z,tn.z)));
    }
  }
  else { if (p3.w >= 2) { float3 o = orm.Sample(lin, i.uv).rgb; ro *= o.g; mt *= o.b; b *= lerp(1, o.r, .7); } if (fmod(p3.w, 2) >= 1) { float3 t = nrm.Sample(lin, i.uv).xyz * 2 - 1; N = mapped(i.p, N, i.uv, normalize(float3(t.xy * p4.z, t.z))); } }
  float4 throughIce=0;
  if (!plain && kind >= 12) solidPBR(i, kind, b, N, ro, mt, fuzz, wet, fibre, align, true, throughIce);
  else if (!plain && kind == 9) { float a = atan2(i.r.y, i.r.x), r = length(i.r.xy); hs = 0; float k = 90; for (int j = 0; j < 2; j++) { hs += (vn(float3(cos(a) * k, sin(a) * k, i.r.z * 5 + j * 9)) - .5) * saturate(1.6 - length(fwidth(i.r)) / max(r, .02) * k * 1.2) * (j ? .4 : .6); k *= 2.3; } }   // 頭の軸から放射に走る毛筋
  else if ((lite == 0 || lite == 2) && kind == 11) { float3 q = i.r * p3.y; float f = saturate(1.35 - length(fwidth(q)) * 1.5); if (f > 0) { float u; float4 h = leaves(q, normalize(i.g), u); N = normalize(N + h.xyz * f); b *= lerp(1, h.w * 1.05, f) * (1 + float3(.30, .06, -.16) * u * f); } }   // 葉の茂み
  else if (kind > 0) { float3 q = i.r * p3.y, g = cross(ddx(i.r), ddy(i.r)); g = pow(abs(g / max(length(g), 1e-20)), 6); g /= dot(g, 1); float f = saturate(1.15 - length(fwidth(q)) * (kind == 7 || kind == 8 ? 0 : 2.1)); if (f > 0) { float h = relief(q, g, kind); hs = (h - .5) * f; N = bump(i.p, N, h * p3.z * f); if (kind < 6) b *= lerp(1, .72 + .38 * h, f * .6); } }
  [branch] if (p2.x < 4 && i.mcB.x > 0) {                                                         // 水の膜：細かい凹凸を埋め、表面をなめらかにする
    float coat = wetCoat(i), still = smoothstep(.62, .92, coat);                                   // still：水が残って、鏡に近くなる所
    N = normalize(lerp(N, bare, max(.6 * coat, .94 * still)));
    ro = lerp(ro, min(ro, lerp(.17, .06, still)), coat);
    b = lerp(b, pow(max(b, 1e-4), 1.45) * .74, max(coat, .72 * saturate(i.mcB.x)) * (1 - mt));     // しみた水の中で光がくり返し吸われ、地の色が暗く濃くなる。むらの間もしめっている
    fuzz *= 1 - coat;
    // 水面で反射した分は下地に届かない。空からの入射は半球平均、視線方向は水のフレネル反射で近似。
    float grazing = 1 - saturate(dot(N, V));
    float reflected = .02 + .98 * grazing * grazing * grazing * grazing * grazing;
    b *= lerp(1, 1 - reflected, coat);
  }
  float nv = saturate(dot(N, V)) + 1e-3, nl = dot(N, sun.xyz), sh = lerp(1, shadowWide(i.p, Ng, role == 0 ? .005 : .002, px), role == 0 ? lerp(.55, 1, shade.a) : 1); float3 F0 = lerp(.04, b, mt), S = sunCol.rgb * sun.w * .42, dif = b * (1 - mt), c;
  S *= cloudShadow(i.p);
  if (!plain && (strand.x>0 || axis.w>0)) {
    float3 ambientLight=irr(N);
    float rough=strand.z>0?strand.z:max(ro,.05);
    float3 sheen=brushedLobe(F0,rough,N,V,sun.xyz,tangentAt(i,N),strand.x);
    float2 split=envPart(rough,nv);
    c=dif*(S*sh*saturate(nl)+ambientLight);
    if(dermis.w<0) {
      float visibility = lerp(1,sh,saturate(nl*8));
      c = lerp(c,dif*(ambientLight+S*i.diffusion*visibility),axis.w);
    }
    else if(axis.w>0)c=scatterLayers(c,dif,ambientLight,S,nl,sh);
    return c+sheen*S*sh+env(reflect(-V,N),rough)*(F0*split.x+split.y);
  }
  if (role == 0) {                                                                     // 肌：赤い光ほど陰へ回り込む
    float3 w = float3(.42, .15, .07), s3 = float3(pow(sh, .55), pow(sh, .85), sh); float3 ir = irr(N); ir = lerp(ir, dot(ir, float3(.2126, .7152, .0722)), .55); c = dif * S * s3 * saturate((nl + w) / (1 + w)) / (1 + w * .5) + dif * ir + (.6 * lobe(.028, ro * 1.04, N, V, sun.xyz) + .4 * lobe(.028, ro * .68, N, V, sun.xyz)) * S * sh; float2 e = envPart(.45, nv); c += env(reflect(-V, N), .45) * (.028 * e.x + e.y) * .8; return c; }
  if (role == 1) {                                                                     // 髪：毛の流れに直角な帯のつや
    float3 dn = normalize(float3(0, 0, -1) + .35 * normalize(i.p - headc.xyz)), T = normalize(dn - N * dot(dn, N) + 1e-5), H = normalize(V + sun.xyz); float a = dot(normalize(T + N * (.06 + hs * .55)), H), d = dot(normalize(T + N * (-.10 + hs * .75)), H), at = smoothstep(-1, 0, dot(T, H));
    float s1 = pow(sqrt(saturate(1 - a * a)), 180) * at, s2 = pow(sqrt(saturate(1 - d * d)), 40) * at, wr = saturate((nl + .3) / 1.3); b *= 1 + hs * .5; c = b * S * sh * wr * .85 + b * irr(N) * .9 + (s1 * .30 + s2 * b * 1.1) * S * sh * saturate(nl * 2 + .4); { float th = thinLight(i.p - Ng * .002, 24, .008, px), fw = saturate(dot(V, -sun.xyz)); c += pow(max(b, 0), .85) * S * th * (.10 + (1.6 * pow(fw, 6) + .5 * fw * fw) * (.45 + 1.1 * pow(1 - nv, 2))) * (.8 + hs * .8); }   // 逆光で毛束を抜けてくる光
    float2 e = envPart(.4, nv); c += env(reflect(-V, N), .4) * (.04 * e.x + e.y) * .6; return c; }
  float2 e = envPart(ro, nv); { float3 fr = F0 * e.x + e.y; gInfo = float4(oct(N), max(fr.r, max(fr.g, fr.b)) * smoothstep(.55, .25, ro), 0); } float3 more = 1 + F0 * (1 / max(e.x + e.y, .05) - 1);    // 粗い面で何度も跳ね返る光の分
  float3 specular;
  [branch] if (!plain && kind == 19) specular = brushedLobe(F0, ro, N, V, sun.xyz, fibre, align*(1-wet)*mt);
  else specular = lobe(F0, max(ro,.05), N, V, sun.xyz);
  c = dif * (S * sh * saturate(nl) + irr(N)) + specular * more * S * sh + env(reflect(-V, N), ro) * (F0 * e.x + e.y) * more;
  // 保存済みの色には既に照明が当たっている。氷の表面反射だけ残す。
  if (throughIce.a>0) c += throughIce.a*(throughIce.rgb-dif*(S*sh*saturate(nl)+irr(N)));
  if (irisA.w > 0) {                                                                  // 葉・花びら・草：裏から当たった光が透ける
    float th = thinLight(i.p, p2.y > .5 && kind == 11 ? .55 : 1.1, .10, px), fw = saturate(dot(V, -sun.xyz)), through = saturate(-nl * .75 + .35); float m = max(b.r, max(b.g, b.b)) + 1e-3; float3 t = b * lerp(b / m, 1, .35) * 1.05; c = c * lerp(1, .82, irisA.w) + t * S * th * irisA.w * through * (.70 + .8 * pow(fw, 4)); }
  if (kind == 18) {
    float nap = saturate(dot(V, fibre)*.45*align+.5);
    float rim = pow(1-saturate(nv),2.4);
    c *= .47 + .38*nap;
    c += sqrt(b) * fuzz * (.11+.63*nap) * rim * (irr(N)+S*sh*saturate(nl+.27));
  } else if (fuzz > 0) { float3 H = normalize(V + sun.xyz); float a = 1 / .35, sn = sqrt(saturate(1 - pow(saturate(dot(N, H)), 2))); c *= 1 - .25 * min(fuzz, 1.2); c += fuzz * sqrt(max(0,b)) * .55 * ((2 + a) * pow(sn, a) / 8 / max(saturate(nl) + nv - saturate(nl) * nv, .05) * saturate(nl) * S * sh + .22 * pow(1 - nv, 4) * irr(N)); }   // 布の毛羽
  return c; }

float3 iris(float l) { float3 a = irisA.rgb, b = irisB.rgb; if (l < .12) return lerp(a * .06, a * .45, saturate((l - .015) / .105)); if (l < .34) return lerp(a * .45, a, (l - .12) / .22); if (l < .66) return lerp(a, b, (l - .34) / .32); return lerp(b, 1, saturate((l - .66) / .29)); }

// 髪・髪飾り・裾の抜きは、雨と同じ繰返しUV・元画像の画素で決める。
void cutout(float2 uv) {
  if(p2.x>=4) {
    if(p2.x==5) clip(mcRead(tex,uv,(int2)irisA.xy,0,(uint)noiseCol.a).a*p2.z-base.a);
    return;
  }
  if (p2.x > 2.5) {
    uint w,h; tex.GetDimensions(w,h);
    uint2 extent = uint2(w,h);
    uint2 pixel = (uint2)(frac(uv)*extent)%extent;
    clip(tex.Load(int3(pixel,0)).a*p2.z-.5);
  }
}
// 頂点側の出力とレジスタ順を合わせる。位置は0、UVは1。
void PSShadowMask(float4 h : SV_Position, float2 uv : TEXCOORD0) { cutout(uv); }
// actorOpt.zw は逆光の補助光と頭の半径の逆数。頭の近くの肌・白目・虹彩で共有。
float3 faceFill(float3 p, float3 N) {
  float mask=1-smoothstep(.9,1.25,distance(p,headc.xyz)*actorOpt.w);
  float3 bounce=normalize(float3(-sun.xy,.32));
  float wrap=saturate((dot(N,bounce)+.25)/1.25);
  float3 incoming=lerp(sunCol.rgb,dot(sunCol.rgb,float3(.2126,.7152,.0722)),.65);
  return incoming*(mask*wrap*actorOpt.z*min(1.,sun.w*.42)*cloudShadow(p));
}

// つやを重ねるアニメ塗り（look.luster）。値は halo/shade/luster.py が、トゥーンでは使わない枠へ入れる
// 種類,ギザギザ,影のやわらかさ：noiseCol.a にまとめた整数　縁の色,つやの色,2つ目の色：noiseCol.rgb　輪の色,外側の色,高さ：irisA　輪の太さ,つや,広がり：irisB　縁の強さ：p0.z　縁の広さ：p1.x　光る強さ：p0.y
// 写実の値（p3・p4）には触れないので、途中で写実や無地へ切り替えても混ざらない
int lusterKind() { uint k = (uint)noiseCol.a; return p2.x < 4 && p1.y <= 0 && k >= 8 && (int)p3.x < 12 ? (int)(k & 7) : 0; }
float3 hexColor(float x) { uint v = (uint)x; float3 c = float3(v >> 16 & 255, v >> 8 & 255, v & 255) / 255.; return c * (c * (c * .305306011 + .682171111) + .012522878); }
float lusterNoise(float x) { float i = floor(x), f = frac(x); f = f * f * (3 - 2 * f); return lerp(h31(float3(i, 3, 7)), h31(float3(i + 1, 3, 7)), f); }
float lusterSpike(float x) { float i = floor(x), f = abs(frac(x) * 2 - 1); f = 1 - f; return f * f * f * (.25 + .75 * h31(float3(i, 11, 5))); }      // 先のとがった山。高さは1本ずつ違う
float3 lusterShade(VO i, float3 b, float3 N, float3 Ng, float3 V, float3 amb, float sh, int kind) {
  float3 L = sun.xyz, H = normalize(V + L), up = normalize(eyeU.xyz), side = normalize(eyeR.xyz), R = reflect(-V, N);
  float nv = saturate(dot(N, V)), fr = 1 - nv, nl = dot(N, L), coat = irisB.g, rough = irisB.b, jag = ((((uint)noiseCol.a >> 3) - 1) & 255) / 255., soft = max(.01, (((uint)noiseCol.a >> 12) & 255) / 255.), pw = sun.w / 3.2;
  float drop = lerp(1, smoothstep(.2, .8, sh), shade.a), lit = smoothstep(.08 - soft, .08 + soft, nl) * drop;
  float3 sunny = b * lerp(1, sunCol.rgb, .5) * min(1.1, .5 + .5 * pw), dark = b * lerp(1, shade.rgb, saturate(look.y * (kind == 1 ? .8 : 1.8))) * amb * min(1, .5 + .5 * pw), c = lerp(dark, sunny, lit);
  float3 rimC = hexColor(noiseCol.r), coatC = hexColor(noiseCol.g), two = hexColor(noiseCol.b); float rx = dot(R, side), ry = dot(R, up);
  float gl = pow(saturate(dot(N, H)), lerp(220, 5, sqrt(rough))) * lerp(.25, 1, lit), box = smoothstep(.15, .55, ry) * (1 - smoothstep(.70, .98, ry)) * (1 - smoothstep(.35, .95, abs(rx)));
  uint capA = (uint)noiseCol.a >> 20; float bl = saturate(dot(b, float3(.3, .5, .2)));      // マットキャップの強さ（0.2きざみ）と、元の色の明るさ
  if (kind == 1) {                                             // 肌：影の際に赤みを置き、縁をほんのり明るくする
    c += b * float3(.30, .045, .03) * (4 * lit * (1 - lit)) * (1 - coat);
    c += coatC * coat * gl;
  } else if (kind == 2) {                                      // 髪
    float3 T = tangentAt(i, N); float th = dot(T, H), sheen = pow(saturate(1 - th * th), lerp(60, 6, rough));
    float across = pow(saturate(dot(N, normalize(V + up * .35 + L * .5))), 5), room = 1 - .75 * saturate(dot(b, float3(.3, .5, .2)));      // room：明るい髪ほど、足す光を控える
    float roll = dot(N, side), wave = pow(saturate(1 - abs(roll - .28 * sign(dot(L, side) + 1e-4)) * 2.6), 2);
    c = lerp(c, c * (.50 + .30 * bl + .52 * across + .30 * wave), min(1, coat * 1.5));               // 束の丸みに沿った明暗
    c += lerp(two, coatC, .35) * coat * (.62 * wave * wave * (.55 + .45 * sheen) + .22 * pow(saturate(1 - abs(roll + .52 * sign(dot(L, side) + 1e-4)) * 3.2), 2)) * lerp(.45, 1, lit) * room;      // 束の中を縦に通る、2本のやわらかい光
    c += (coatC * lerp(b, 1, .35) * .75 + two * .22) * coat * sheen * across * lerp(.35, 1, lit) * room;
    c += two * b * .30 * coat * smoothstep(.15, -.75, dot(N, side) * sign(dot(L, side) + 1e-4)) ;      // 光と反対の側は、2つ目の色へ寄せる
    float3 q = i.p - headc.xyz; float r = length(q), el = q.z / max(r, 1e-4), hz = normalize(V + L).z;      // 頭を球とみた高さ
    float u = i.uv.x * 46, big = lusterNoise(u * .55 + 3), mid = lusterNoise(u * 2.1 + 17), d = el - (.30 + .55 * hz + irisA.b) - (big - .5) * .16 * jag, w = irisB.r * lerp(1, .25 + 1.5 * mid * big * 2, jag);
    float a = w * (.40 + 1.5 * jag * lusterSpike(u * 1.5)), z = w * (.55 + jag * (2.8 * lusterSpike(u * .95 + 41.3) + .8 * lusterSpike(u * 2.7 + 5))), e = fwidth(d) + 1e-4;
    float ball = 1 - saturate(dot(q / max(r, 1e-4), V)), halo = smoothstep(.62, 1.02, ball) * (1 - smoothstep(.16, .26, r));      // 頭の丸みに沿って、縁の色を広く回す
    c = lerp(c, b * lerp(rimC, 1, .55 * (1 - room)) * (.75 + .35 * across + .22 * (1 - room)) + rimC * (.09 + .20 * across) * room, saturate(halo * p0.z * (.45 + .30 * room)));
    float near = 1 - smoothstep(.17, .24, r), on = near * lerp(.22, 1, lit) * smoothstep(.02, .30, nv) * smoothstep(.30, .50, big * .55 + mid * .55);
    float outer = smoothstep(-z * 1.35 - w * .22 - e, -z * 1.35 - w * .22 + e, d) * (1 - smoothstep(a * 1.25 + w * .2 - e, a * 1.25 + w * .2 + e, d)), inner = smoothstep(-z - e, -z + e, d) * (1 - smoothstep(a - e, a + e, d));
    float3 A = hexColor(irisA.r), B = hexColor(irisA.g);
    c = lerp(c, lerp(c, B, .8), outer * on * .75); c = lerp(c, A, inner * on * .85); c += .75 * inner * on * exp(-d * d / (w * w * .30)) * across * across * smoothstep(.45, .8, big);
    float d2 = d - irisB.r * 3.6, a2 = irisB.r * (.12 + 1.1 * lusterSpike(u * 2.3 + 9)) * mid; c = lerp(c, lerp(B, 1, .35), .5 * on * smoothstep(-a2 - e, -a2 + e, d2) * (1 - smoothstep(a2 - e, a2 + e, d2)));
  } else if (kind == 4) {                                      // 金属：上下に帯の映り込み
    float band = ry + .18 * rx; c = b * (.42 + .75 * smoothstep(-.35, .60, band)) * lerp(lerp(shade.rgb, 1, .4), 1, lit);
    c += b * two * 1.4 * (1 - smoothstep(-.75, -.15, band)); c += coat * (coatC * gl * 1.3 + .55 * (b + .3) * smoothstep(.40, .47, band) * (1 - smoothstep(.62, .70, band)));
  } else if (kind == 5) {                                      // 石：中が明るく、面ごとにきらめく
    c = b * (.45 + .9 * nv * nv + p0.y * .7) + coat * (gl * 1.6 + .35 * box) * coatC + two * .35 * smoothstep(.0, -.7, ry);
  } else if (kind == 6) {                                      // 花・羽：薄く透け、裏からの光が抜ける
    c = lerp(c, b * lerp(two, 1, .55) * (.75 + .35 * saturate(.5 + .5 * nl)), .55); c += b * p0.y * (.35 + saturate(-nl)) ; c += coat * gl * coatC;
  } else {                                                     // 布・革：広いつやと、下や横からの色のついた照り返し
    float3 tint = lerp(b * 1.6, coatC, .45); float deep = 1 - saturate(dot(b, float3(.3, .5, .2)) * 1.4); c *= 1 - coat * (.22 * smoothstep(.25, -.55, ry) + .55 * deep * smoothstep(.15, .85, fr));      // 暗い革は、横を向く面を沈めて締める
    float s1 = sign(dot(L, side) + 1e-4), wide = pow(saturate(dot(N, normalize(V + up * .34 + L * .40))), lerp(46, 4, sqrt(rough)));      // 見る向きへ寄せた、丸く広いつや
    float3 flatN = normalize(N - up * dot(N, up) * .8); float fold = pow(saturate(dot(flatN, normalize(V + side * .42 * s1))), 16) * smoothstep(.98, .80, dot(N, V));      // 縦のひだに沿う光。正面を向いた平らな面には出さない
    c += coat * tint * (.62 * wide * lerp(.55, 1, lit) + .45 * wide * wide * wide + .55 * gl * rough); c += coat * lerp(two, coatC, .45) * .40 * fold * lerp(.4, 1, lit) * (.35 + .65 * deep); c += coat * two * (.20 * smoothstep(.10, -.60, ry) + .16 * fr * fr + .05 * smoothstep(.3, .9, abs(rx))) * (.4 + .6 * b);
  }
  if (capA > 0) {                                              // マットキャップ：カメラから見た面の向きで、丸い絵を引く。0.5 より暗い所は掛けて沈め、明るい所は光として足す
    float3 cr = normalize(cross(up, V)), cu = cross(V, cr); float2 q = float2(dot(N, cr), dot(N, cu)); float2 fw = fwidth(q) * 128;
    float3 t = orm.SampleLevel(lin, float2(.5 + .47 * q.x, .5 - .47 * q.y), log2(max(max(fw.x, fw.y), 1))).rgb * 2 - 1; float a = capA * .2;
    c *= 1 + min(t, 0) * min(a, 1) * (1 - .55 * bl); t = max(t, 0); c += t * t * a * lerp(.28, 1, lit) * (1 - saturate(c)) * (kind == 1 ? b : 1);
  }
  float rim = smoothstep(1 - p1.x, 1, fr), edge = smoothstep(.80, .97, fr), back = .55 + .45 * saturate(.5 - .5 * nl) + 1.1 * saturate(-dot(V, L)) * smoothstep(-.9, .2, nl);      // 光が後ろへ回るほど、縁の光を強く残す
  if (kind == 6 && p2.z < 1) return c + rimC * p0.z * (rim * .5 + edge * .7);
  return c + rimC * p0.z * (rim * rim * .55 + edge * .6) * back * (1 - .5 * saturate(dot(c, .33)));
}
float4 surface(VO i, bool front, bool grass, int lite) {
  [branch] if (p2.z < 1 && (int)look.x == 0 && lusterKind() == 6) clip(front ? 1 : -1);      // 透ける花は、裏の面を重ねない（表と裏が混ざると網目に見える）
  float3 V = normalize(cam.xyz - i.p), N = normalize(i.n), Ng = normalize(i.g); if (!front && fmod(irisB.w, 2) < .5) { N = -N; Ng = -Ng; } float3 b = base.rgb; float al = p2.z; bool plain = lite > 0; int mode = plain ? (lite == 3 ? 0 : 1) : (int)look.x, role = grass || lite == 1 || lite == 2 ? 4 : (int)p1.w;
  float3 mcEmit = 0;
  if(!plain && p2.x>=4) {
    float4 t=mcRead(tex,i.uv,(int2)irisA.xy,0,(uint)noiseCol.a);
    b=t.rgb*base.rgb;
    float alpha=t.a*al*i.c.a;
    if(p2.x==5) clip(alpha-base.a);
    al=p2.x==6?alpha:1;
    uint ew,eh; tex.GetDimensions(ew,eh);
    mcEmit=noiseCol.rgb*mcRead(tex,i.mcB.zw,int2(p3.y,(int)eh-(int)irisA.y),(int)irisA.y,(uint)p3.z>>5).rgb;
  }
  else if (p2.x > .5) { cutout(i.uv); float4 t = tex.Sample(lin, i.uv); b = p2.x == 2 ? iris(dot(t.rgb, float3(.2126, .7152, .0722))) : t.rgb * base.rgb; }
  if (p2.y > .5) b *= i.c.rgb;
  if (mode == 2) b = role == 9 ? b : float3(.62, .58, .56);
  if (!plain && role == 9 && mode == 1 && p4.w > 0) {                                                                  // 目：まわりの光で明るさが変わり、角膜が空を映す
    float3 S = sunCol.rgb * sun.w * .42; float sh = shadowAt(i.p, Ng, .004);
    S *= cloudShadow(i.p);
    if (p4.w > 2.5) { float3 e = env(reflect(-V, N), .04), h = lobe(.03, .10, N, V, sun.xyz) * S * sh; float a = saturate(.03 + .97 * pow(1 - saturate(dot(N, V)), 5)); float3 r = e * a + min(h, 4); float m = saturate(max(r.r, max(r.g, r.b))); return float4(r / max(m, 1e-3), m); }
    float3 eyeLight=lerp(1, irr(N) + S * sh * saturate(dot(N, sun.xyz) * .7 + .3), p4.w > 1.5 ? .75 : .55);
    if(actorOpt.z>0 && sun.w>0 && p2.w<.5) eyeLight+=min(saturate(1-eyeLight),faceFill(i.p,N));
    return float4(b*eyeLight, 0); }
  if (!plain && role == 9 && p2.x>=4) return float4(b,al);
  if (!plain && role == 9 && mode == 0 && lusterKind() == 7) {                                                      // つやの塗りの瞳：下側が内から光る
    float2 e = i.uv - .5; float l = dot(b, float3(.2126, .7152, .0722)), g = smoothstep(.02, .42, e.y + .12) * smoothstep(.50, .36, length(e)); b *= 1 + p0.y * g * (1.1 - .8 * saturate(l * 1.6)); }
  if (!plain && role == 9) return float4(b * (1 + p0.w), al < 1 ? al : 0);                                   // 光を受けない（目・線）
  if (p2.w > .5 && role != 5 && p0.w <= 0 && gi.w > 0 && mode != 2) b = min(b * (1 + lamps(i.p, N, Ng, 0, 0, true) / (1 - body[0].yzw)), 6);   // 効果で暗くした所でも、灯りの分は暗くしない
  if (p1.y > 0 && mode != 2 && !(mode == 1 && p3.x >= 12)) b = lerp(b, noiseCol.rgb, p1.y * smoothstep(.40, .62, fbm(i.p * p1.x, 4)));
  if (!plain && role == 5) {                                                                     // 水面
    float3 q = float3(i.p.xy * 1.6, sky.w * .5); float e = .08; float h = fbm(q, 3); N = normalize(float3(h - fbm(q + float3(e, 0, 0), 3), h - fbm(q + float3(0, e, 0), 3), e * 2.2 * (mode == 1 ? 1.6 + 9 * length(fwidth(q.xy)) : 1)));
    if (weather.w>0 && mode!=2) N = normalize(N + float3(rainWave(i.p.xy,length(fwidth(i.p.xy))),0));
    // EI10 水面に映る空の色は既に照明済み。雲の透過率を掛けるのは太陽の輝点だけ。
    float glint = 1;
    [branch] if (spare[6].z>0) glint = saturate(sun.w/3.2)*cloudShadow(i.p);
    float f = pow(1 - saturate(dot(N, V)), 4); float3 R = reflect(-V, N); R.z = abs(R.z); if (mode == 1) gInfo = float4(oct(N), .25 + .7 * f, 0); float3 w = lerp(b, mode == 1 ? env(R, .002) : skyColor(R, false), .25 + .7 * f) + sunCol.rgb * step(.9965, dot(R, sun.xyz)) * 1.2 * glint; float z = 1 - exp(-distance(cam.xyz, i.p) * sky.z / 110); return float4(lerp(w, horizon.rgb, z), al); }
  float3 S = N; if (p0.x > 0 && mode != 1) S = normalize(lerp(N, normalize(i.p - headc.xyz), p0.x));
  float sh = shadowAt(i.p, Ng, role == 0 ? .005 : .002), nl = dot(S, sun.xyz), pw = sun.w / 3.2; float3 amb = lerp(1, skyColor(float3(0, 0, .3), false) / max(1e-3, max(horizon.r, max(horizon.g, horizon.b))), .35); float3 c;
  if (mode == 0) {
    float mid = role == 0 ? .02 : (role == 4 ? .12 : .16), sf = max(.006, look.z * (role == 4 ? 3 : 1)); float lit = smoothstep(mid - sf, mid + sf, nl) * lerp(1, smoothstep(.35, .65, sh), shade.a);   // shade.a：落ち影を受ける割合
    [branch] if (lit > 0) lit *= cloudShadow(i.p);
    amb *= lerp(1, gnd.rgb / max(1e-3, max(gnd.r, max(gnd.g, gnd.b))), gnd.w * saturate(.5 - .5 * Ng.z));   // 下を向く面は、地面の色を受ける
    float3 st = 1 - look.y * (role == 0 ? .8 : 1) * (1 - shade.rgb); c = lerp(b * st * amb * min(1, .45 + .55 * pw), b * lerp(1, sunCol.rgb, sun.z > .26 ? .4 : .75) * min(1.08, .5 + .5 * pw), lit);
    [branch] if (!plain && lusterKind() > 0 && p2.w < .5) c = lusterShade(i, b, N, Ng, V, amb, sh, lusterKind());
    else if (p0.y > 0) { float3 H = normalize(V + sun.xyz); c += p0.y * smoothstep(.90, .96, pow(saturate(dot(N, H)), 4)) * lit * sunCol.rgb; c += p0.y * .35 * smoothstep(.2, .9, N.z * .5 + .5 + .3 * sin(dot(i.p, 40))) * b; }
    [branch] if (p2.x < 4 && i.mcB.x > 0) {                                                       // R25 ぬれた面：浅い角度ほど空を映し、太陽の側に輝きを置く
      float coat = wetCoat(i), f = 1 - saturate(dot(N, V)); float3 R = reflect(-V, N); R.z = abs(R.z);
      c = lerp(c, skyColor(R, false), coat * (.04 + .52 * f * f * f)) + coat * lit * .40 * smoothstep(.975, .988, dot(R, sun.xyz)) * sunCol.rgb;
    }
    // p2.w の負値は縁光専用の分類。元の陰影・影・写実材質には影響させない。
    if(lt[0].x>0) { if(role<=3 && p2.w<.5) gInfo.xy=float2((p2.w<0?-p2.w:role+1)/8.,sh); }
    else if (lusterKind() == 0) {    float fr = 1 - saturate(dot(Ng, V)); c += p0.z * smoothstep(.62, .74, fr) * (.35 + .65 * lit) * sunCol.rgb * lerp(1, b, .4); }
  } else if (mode == 1) c = real(b, i, N, Ng, V, role, i.h.xy, grass ? 0 : (int)p3.x, lite); // 写実
  else {                                                                               // 無地
    float wrap = role == 0 ? saturate((nl + .25) / 1.25) : saturate(nl), nv = saturate(dot(N, V)) + 1e-3, nh = saturate(dot(N, normalize(V + sun.xyz)));
    c = (b * wrap + .02 * pow(nh, 24)) * sunCol.rgb * sun.w * .42 * sh + b * (.42 + .12 * N.z) * .9 + .04 * skyColor(reflect(-V, N), false) * (.25 + .5 * pow(1 - nv, 4)); }
  [branch] if (any(body[0].yzw > 0) && p2.w < .5) c *= 1 - .80 * body[0].yzw;   // 人物は、読めるように背景より浅く暗くする
  if (!plain && p2.w < .5 && mode != 2 && gi.w > 0) { float3 e = lamps(i.p, S, Ng, .10, mode == 0 ? .14 : 0, false); float g = max(e.r, max(e.g, e.b)); if (g > 0) { float3 k = max(b, 0), u = max(c, 0), m = max(k * lampK.rgb * lerp(1, e / g, .35) * 1.05, u + 1e-4); c = m - (m - u) * exp(-k * e / m); } }   // 元の色より明るくは飛ばさない
  [branch] if(lt[12].x>0 && mode!=2) c+=localAreas(i.p,N,V,b,p2.w>.5);
  if(mode==1 && role==0 && p2.w<.5 && actorOpt.z>0 && sun.w>0) {
    float3 lum=float3(.2126,.7152,.0722);
    float lit=dot(c,lum)/max(.001,dot(b,lum));
    c+=b*faceFill(i.p,N)*(1-smoothstep(.28,.75,lit));
  }
  if(mode==1 && lt[546].w>0 && abs(i.p.z-lt[546].z)<lt[547].y && N.z>.05) {
    float2 uv=(i.p.xy-lt[546].xy)/lt[547].x+.5;
    if(all(uv>=0) && all(uv<1))
      c+=b*lt[548].rgb*causticMap.SampleLevel(clampS,uv,0)*N.z*lt[546].w;
  }
  c += b * p0.w; if(mode!=2) c+=mcEmit; if (p2.w > 0 && mode != 2) c = cloudAir(i.p,c);
  [branch] if (any(body[0].yzw > 0) && p2.w > .5) c *= 1 - body[0].yzw;
  [branch] if (mode == 0 && al < 1 && lusterKind() == 6) { float f = 1 - saturate(dot(N, V)); al = lerp(al, 1, saturate(f * f * 1.6 + .25 * smoothstep(.55, .95, f))); }      // 透ける花：斜めから見る縁ほど濃い
  return float4(c, al < 1 ? al : role == 0 ? .5 * shade.a * shade.a : role == 1 ? .7 : 1); }     // 不透明な面の a は、近くの陰を受ける割合（顔・目・線は 0）
float2 oct(float3 n) { n /= abs(n.x) + abs(n.y) + abs(n.z); float2 e = n.z >= 0 ? n.xy : (1 - abs(n.yx)) * (n.xy >= 0 ? 1. : -1.); return e * .5 + .5; }
float3 unoct(float2 e) { e = e * 2 - 1; float3 n = float3(e, 1 - abs(e.x) - abs(e.y)); if (n.z < 0) n.xy = (1 - abs(n.yx)) * (n.xy >= 0 ? 1. : -1.); return normalize(n); }
struct Two { float4 c : SV_Target0; float4 g : SV_Target1; };
bool bodied(VO i) { return body[0].x > 0 && p2.w < .5 && p2.x < 4 && i.mcA.w > .5; }
Two PSMain(VO i, bool front : SV_IsFrontFace) { Two o; o.c = surface(i, front, false, 0); o.g = gInfo; if(lt[0].z>0) o.g.w=step(.0001,p0.w);
  [branch] if (any(body[0].yzw > 0) && (int)p1.w == 9 && p2.w < .5) o.c.rgb *= 1 - .5 * body[0].yzw;
  [branch] if (bodied(i)) { float cover = 0, glow = 0, cut = 9; o.c.rgb = bodyColor(o.c.rgb, i.r, i.p, normalize(i.n), p2.y > .5 ? saturate(dot(i.c.rgb, .34)) : .75, false, cover, glow, cut); if (p2.z >= 1) o.c.a *= 1 - max(cover, glow); if (lt[0].z>0) o.g.w = max(o.g.w, step(.05, glow)); clip(cut); }
  return o; }
// ふつうの背景（地面・壁・幹・葉）。人物・水面・立体の材質・布・毛・複数の画像の分岐を省く。式は PSMain と同じ。使わない分岐が同居するだけで、Metal では写実の地面が2倍以上重くなる。選ぶ条件は halo_gpu.cpp の shader
Two lite(VO i, bool front, int kind) { Two o; o.c = surface(i, front, false, kind); o.g = gInfo; if(lt[0].z>0) o.g.w=step(.0001,p0.w); return o; }
Two PSPlain(VO i, bool front : SV_IsFrontFace) { return lite(i, front, 1); }
Two PSLeaf(VO i, bool front : SV_IsFrontFace) { return lite(i, front, 2); }        // 葉の茂み（凹凸 11）
Two PSPlainToon(VO i, bool front : SV_IsFrontFace) { return lite(i, front, 3); }   // トゥーンの背景
// 草の株は背景・凹凸なし。共通の陰影計算から他素材の分岐をコンパイル時に省く。
Two PSTuft(VO i) { Two o; o.c = surface(i, true, true, 0); o.g = gInfo; return o; }
float4 PSInk(VO i) : SV_Target { clip(i.c.a - .02); cutout(i.uv); float3 c = float3(.035, .018, .030); if (p2.y > .5) c = lerp(c, i.c.rgb * .10, .7); else c = lerp(c, base.rgb * .10, .6); if (p2.w > 0) c = lerp(horizon.rgb, c, exp(-distance(cam.xyz, i.p) * sky.z / 110));
  [branch] if (any(body[0].yzw > 0) && p2.w > .5) c *= 1 - body[0].yzw;
  [branch] if (bodied(i)) { float a = 0, b = 0, cut = 9; c = bodyColor(c, i.r, i.p, normalize(i.g), .7, true, a, b, cut); clip(cut); }
  return float4(c, 0); }

struct Q { float4 h:SV_Position; float2 uv:U; };
float PSIceDepth(Q q):SV_Target { return depthMS.Load(int2(q.h.xy),0); }
// 照明・霞・色調補正の前の平面断面。行は上から下、緑は +V（上）。
struct Maps { float4 albedoHeight:SV_Target0; float4 normalRM:SV_Target1; };
Maps PSBake(Q pixel) {
  float2 xy = (pixel.h.xy + float2(0, LP[0].z) - .5*LP[0].x)
            * float2(1,-1) * (LP[0].y / LP[0].x);
  float3 pos = float3(xy, LP[0].w);
  VO i = (VO)0;
  i.p = i.r = pos;
  float3 local = LP[1].x == 1 ? pos.zxy : LP[1].x == 2 ? pos.xzy : pos;
  // 積層の縦断面は画像の上端が地表。地上の空間に表面色を引き伸ばさない。
  if (p3.x >= 20 && LP[1].x != 0) local.z -= .5*LP[0].y;
  i.uv = local.xy; i.c.a = local.z;
  float3 b = base.rgb, n = float3(0,0,1), fibre = 0;
  float ro = p4.x, mt = p4.y, fuzz = p4.w, wet = 0, alignment = 0;
  float4 unused;
  float h = solidPBR(i, (int)p3.x, b, n, ro, mt, fuzz, wet, fibre, alignment, false, unused);
  Maps outMaps;
  outMaps.albedoHeight = float4(b,h);
  outMaps.normalRM = float4(n.xy,ro,mt);
  return outMaps;
}
Q VSQuad(uint id : SV_VertexID) { Q o; o.uv = float2((id << 1) & 2, id & 2); o.h = float4(o.uv * float2(2, -2) + float2(-1, 1), 1, 1); return o; }
float4 PSSky(Q q) : SV_Target { float4 a = mul(IVP, float4(q.uv.x * 2 - 1, 1 - q.uv.y * 2, 1, 1)); if ((int)look.x == 2) return float4(.80, .80, .82, 1); float3 c = skyColor(normalize(a.xyz / a.w - cam.xyz), true); [branch] if (any(body[0].yzw > 0)) c *= 1 - body[0].yzw; return float4(c, 0); }
float4 PSDown(Q q) : SV_Target { float3 c = 0; float m = 0; int n = (int)size.w; float w = 0; for (int x = 0; x < n; x++) for (int y = 0; y < n; y++) { float4 t = src.Load(int3(floor(q.h.xy) * n + int2(x, y), 0)); float3 s = min(max(t.rgb, 0), 64); m += t.a; float k = 1 / (1 + max(s.r, max(s.g, s.b))); c += s * k; w += k; } return float4(c / w, m / (n * n)); }
// 物の近くの柔らかい陰。奥行き → 近くの面にふさがれた割合 → ならし。eyeF：前の向き・奥行きの係数、eyeR・eyeU：画面の右・上（画面の端までの傾き）、eyeU.w：強さ
float4 PSDepth(Q q) : SV_Target { int n = (int)size.w; float z = depthMS.Load(int2(floor(q.h.xy) * n + n / 2), 0); return min(eyeR.w / min(z + eyeF.w, -1e-7), 1e4); }
float3 posAt(int2 p) { p = clamp(p, 0, int2(size.xy) - 1); float2 e = (p + .5) / size.xy * 2 - 1; return (eyeF.xyz + eyeR.xyz * e.x - eyeU.xyz * e.y) * src.Load(int3(p, 0)).r; }
float4 PSNear(Q q) : SV_Target {
  int2 p = int2(q.h.xy); float z = src.Load(int3(p, 0)).r; if (z > 200) return float4(0, z, 0, 0); float3 P = posAt(p), a = posAt(p + int2(1, 0)) - P, b = P - posAt(p - int2(1, 0)), c = posAt(p + int2(0, 1)) - P, d = P - posAt(p - int2(0, 1));
  float3 N = normalize(cross(p.y == 0 || (p.y < int(size.y) - 1 && dot(c, c) < dot(d, d)) ? c : d, p.x == 0 || (p.x < int(size.x) - 1 && dot(a, a) < dot(b, b)) ? a : b)); float r = clamp(size.y * size.z * z * .045, .012, .6), px = r / (size.z * z), s = 0; int k = (p.x & 3) + (p.y & 3) * 4; float t0 = ((k * 7) & 15) / 16.;
  for (int i = 0; i < 20; i++) { float u = (i + .5 + t0 * .9) / 20, t = i * 2.39996 + t0 * 6.28318; int2 g = p + int2(round(float2(cos(t), sin(t)) * px * u)); if (any(g < 0) || any(g >= int2(size.xy))) continue; float3 v = posAt(g) - P; float l = dot(v, v), f = saturate(1 - l / (r * r)); s += f * saturate((dot(v, N) - .0008 * z - .03 * r) / sqrt(l + 1e-9)); }
  return float4(smoothstep(.05, 1, saturate(s / 20 * 5)), z, 0, 0); }
// 画面に写っている面からの照り返し。明るい面の色が、近くの面へ移る
float3 faceN(int2 p, float3 P) { float3 a = posAt(p + int2(1, 0)) - P, b = P - posAt(p - int2(1, 0)), c = posAt(p + int2(0, 1)) - P, d = P - posAt(p - int2(0, 1)); return normalize(cross(dot(c, c) < dot(d, d) ? c : d, dot(a, a) < dot(b, b) ? a : b) + 1e-12); }
float4 PSBounce(Q q) : SV_Target {
  int2 p = int2(q.h.xy); float z = src.Load(int3(p, 0)).r; if (z > 200 || src2.Load(int3(p, 0)).a <= 0) return float4(0, 0, 0, z); float3 P = posAt(p), N = faceN(p, P), s = 0; float r = clamp(size.y * size.z * z * .22, .05, 2) * gi.y, px = r / (size.z * z); int k = (p.x & 3) + (p.y & 3) * 4; float t0 = ((k * 7) & 15) / 16.;
  for (int i = 0; i < 24; i++) { float u = (i + .2 + t0 * .8) / 24, t = i * 2.39996 + t0 * 6.28318; int2 g = p + int2(round(float2(cos(t), sin(t)) * px * u)); if (any(g < 0) || any(g >= int2(size.xy))) continue; float3 G = posAt(g), v = G - P; float l2 = dot(v, v), zg = src.Load(int3(g, 0)).r; if (l2 > r * r * 2 || zg > 200) continue;
    // 受ける面の外側にある点は寄与しない。相手側の法線を作る深度4点の読み出しを省く。
    float3 d = v / sqrt(l2 + 1e-9);
    float cr = dot(d, N);
    [branch] if (cr <= .02) continue;
    float3 n = faceN(g, G);
    float ce = -dot(d, n);
    if (ce <= .02) continue;
    float cv = max(dot(n, -normalize(G + 1e-9)), .25); s += min(max(src2.Load(int3(g, 0)).rgb, 0), 3) * min(cr * ce / (3.14159 * max(l2, 4e-4)) * size.z * size.z * zg * zg / cv * 2 * u * 3.14159 * px * px / 24, .5); }
  return float4(min(s, 1.5), z); }
// 画面の奥行きをたどって、映る物を探す。見つからなければ空と地面のまま
Texture2DMS<float4> infoMS : register(t7);
float4 PSReflect(Q q) : SV_Target {
  int2 p = int2(q.h.xy); int n = (int)size.w; float4 g = infoMS.Load(p * n + n / 2, 0); float z = src.Load(int3(p, 0)).r; if (g.z < .02 || z > 200) return 0;
  float3 P = posAt(p), N = unoct(g.xy), V = normalize(P), R = reflect(V, N); g.z *= smoothstep(.55, .85, N.z); if (dot(R, N) <= 0 || g.z < .02) return 0;   // 床や水面だけ。曲がった面は周りの景色の絵に任せる
  float t = .03 * z, last = 0, far = min(z * 4, 25); bool hit = false; float2 uv = 0; P += N * .008 * z;
  for (int i = 0; i < 56 && t < far; i++) { float4 h = mul(VP, float4(cam.xyz + P + R * t, 1)); if (h.w < .05) break; uv = float2(h.x, -h.y) / h.w * .5 + .5; if (any(uv < 0) || any(uv > 1)) break; float d = h.w - src.Load(int3(uv * size.xy, 0)).r; if (d > 0) { if (d < min((t - last) * 1.3 + .01 * z, .35)) hit = true; break; } last = t; t = t * 1.09 + .006 * z; }
  if (!hit) return 0;
  for (int k = 0; k < 6; k++) { float m = (last + t) * .5; float4 h = mul(VP, float4(cam.xyz + P + R * m, 1)); float2 u = float2(h.x, -h.y) / h.w * .5 + .5; if (h.w > src.Load(int3(u * size.xy, 0)).r) { t = m; uv = u; } else last = m; }
  { int2 g2 = int2(uv * size.xy); if (dot(faceN(g2, posAt(g2)), R) > .05) return 0; }   // 裏側は写っていない
  float2 e = min(uv, 1 - uv); float f = saturate(min(e.x, e.y) * 10) * saturate(1.2 - t / far) * smoothstep(-.7, -.2, dot(R, V)) * saturate((far - t) / far * 2); return float4((min(src2.SampleLevel(clampS, uv, 0).rgb, 4) - env(R, .1)) * g.z * f * mirr.x, f); }
// 照り返し・陰・映り込みを合わせる。ピントのぼけは、合わせたあとの絵に掛ける
float3 together(float4 c0, int2 p, Texture2D near) { float3 c = c0.rgb; if (gi.x > 0) c *= 1 + gi.x * c0.a * nrm.Load(int3(p, 0)).rgb; if (eyeU.w > 0) { float2 o = near.Load(int3(p, 0)).rg; c *= lerp(1, float3(.42, .38, .52), eyeU.w * c0.a * o.r * exp(-o.g / 40)); } return c; }
// LT02 一番手前の部品の内側にだけ、指定した方向の深度差から縁光を置く。
float3 rimAt(int2 p){
  float4 info=ltInfo.Load(p*(int)size.w+(int)size.w/2,0);
  int role=(int)round(info.x*8)-1;
  if(role<0 || role>3) return 0;
  float z=ltZ.Load(int3(p,0));
  int2 dirs[4]={int2(-1,0),int2(1,0),int2(0,-1),int2(0,1)};
  float3 c=0;
  [unroll] for(int k=0;k<4;k++) {
    float4 tint=lt[2+k], parm=lt[6+k];
    if(tint.w<=0) continue;
    float radius=parm.x*lt[11][role];
    float mask=0;
    [unroll] for(int j=1;j<=4;j++) {
      float r=max(1,round(radius*j*.25));
      int2 q=clamp(p+dirs[k]*(int)r,0,int2(size.xy)-1);
      float dz=ltZ.Load(int3(q,0))-z;
      float weight=saturate((radius+.5-r)/max(.01,parm.z*radius)+.25);
      mask=max(mask,weight*smoothstep(.5*parm.y,parm.y,dz));
    }
    c+=tint.rgb*tint.w*mask*lerp(1,info.y,parm.w);
  }
  return lt[10][role]*c;
}
float4 PSCompose(Q q) : SV_Target { int2 p = int2(q.h.xy); float3 c = together(src.Load(int3(p, 0)), p, src4), r = 0; if (lt[0].x>0) c+=rimAt(p); if (mirr.x > 0) { float w = 0; for (int x = -1; x <= 1; x++) for (int y = -1; y <= 1; y++) { float k = x == 0 && y == 0 ? 2 : 1; r += src2.Load(int3(clamp(p + int2(x, y), 0, int2(size.xy) - 1), 0)).rgb * k; w += k; } r /= w; } return float4(max(c + r, max(c, 0) * .15), 1); }
float blurAt(float z) { return min(lens.y * abs(z - lens.x) / z, lens.z); }   // ぼけの直径（画素）
float4 PSLens(Q q) : SV_Target {   // 1点の光は、ぼけの円の面積に広がる
  int2 p = int2(q.h.xy); float z = src.Load(int3(p, 0)).r, r0 = blurAt(z) * .5, R = r0; int j = (p.x & 1) + (p.y & 1) * 2; float t0 = j * 1.5708 * .4;
  for (int m = 0; m < 24; m++) { float r = sqrt((m + .5) / 24) * lens.z * .5, a = m * 2.39996; float2 u = clamp(q.h.xy + float2(cos(a), sin(a)) * r, 0, size.xy - 1); float zs = src.Load(int3(u, 0)).r, rs = blurAt(zs) * .5; if (zs < z * .98 && rs > r - 1.5) R = max(R, rs); }   // 手前のぼけた物がかぶる範囲
  float3 c = src2.Load(int3(p, 0)).rgb; if (R < .6) return float4(c, 1); float w = .318 / max(r0 * r0, .32); float3 s = c * w;
  for (int i = 0; i < 96; i++) { float r = sqrt((i + .5) / 96) * R, a = i * 2.39996 + t0; float2 u = clamp(q.h.xy + float2(cos(a), sin(a)) * r, 0, size.xy - 1); float zs = src.Load(int3(u, 0)).r, rs = blurAt(zs) * .5; if (zs > z * 1.02) rs = min(rs, r0);   // 奥の物は、手前のはっきりした物へにじまない
    float k = saturate(rs - r + .5) * R * R / 96 / max(rs * rs, .32); s += min(src2.SampleLevel(clampS, u / size.xy, 0).rgb, 8) * k; w += k; }
  return float4(s / w, 1); }
float4 softGi(int2 p, int2 d) { float4 c = src.Load(int3(p, 0)); float3 s = c.rgb; float w = 1; for (int i = -6; i <= 6; i++) if (i) { float4 t = src.Load(int3(clamp(p + d * i, 0, int2(size.xy) - 1), 0)); float k = exp(-i * i / 18.) * saturate(1 - abs(t.a - c.a) / (.02 * c.a + 1e-4)); s += t.rgb * k; w += k; } return float4(s / w, c.a); }
float4 PSGiX(Q q) : SV_Target { return softGi(int2(q.h.xy), int2(1, 0)); }
float4 PSGiY(Q q) : SV_Target { return softGi(int2(q.h.xy), int2(0, 1)); }
float4 soft(int2 p, int2 d) { float2 c = src.Load(int3(p, 0)).rg; float s = c.r, w = 1; for (int i = -4; i <= 4; i++) if (i) { float2 t = src.Load(int3(clamp(p + d * i, 0, int2(size.xy) - 1), 0)).rg; float k = exp(-i * i / 10.) * saturate(1 - abs(t.g - c.g) / (.02 * c.g + 1e-4)); s += t.r * k; w += k; } return float4(s / w, c.g, 0, 0); }
float4 PSSoftX(Q q) : SV_Target { return soft(int2(q.h.xy), int2(1, 0)); }
float4 PSSoftY(Q q) : SV_Target { return soft(int2(q.h.xy), int2(0, 1)); }
float4 PSBright(Q q) : SV_Target { float3 c = src.SampleLevel(clampS, q.uv, 0).rgb; float l = max(c.r, max(c.g, c.b)); if(lt[0].y>0){
    if(lt[0].z>0) c*=ltInfo.Load(int2(q.uv*size.xy*size.w),0).w;
    return float4(c*smoothstep(lt[1].x,lt[1].x+lt[1].y,l),1);
  }
  return float4(c * smoothstep(.80, 1.25, l), 1); }
float4 blur(float2 uv, float2 d) { if(lt[0].y>0) d*=lt[1].z; float3 c = 0; float s = 0; for (int i = -8; i <= 8; i++) { float w = exp(-i * i / 24.); c += src.SampleLevel(clampS, uv + d * i, 0).rgb * w; s += w; } return float4(c / s, 1); }
float4 PSBlurX(Q q) : SV_Target { uint w, h; src.GetDimensions(w, h); return blur(q.uv, float2(1. / w, 0)); }
float4 PSBlurY(Q q) : SV_Target { uint w, h; src.GetDimensions(w, h); return blur(q.uv, float2(0, 1. / h)); }
// 明るすぎる所だけを丸め、中間の色は変えない（Khronos PBR Neutral の式）
float3 tone(float3 c) { float x = min(c.r, min(c.g, c.b)); c -= x < .08 ? x - 6.25 * x * x : .04; float m = max(c.r, max(c.g, c.b)); if (m < .76) return c; float n = 1 - .0576 / (m - .52); c *= n / m; return lerp(n, c, 1 / (.15 * (m - n) + 1)); }
float4 PSFinal(Q q) : SV_Target {
  float4 c0 = src.SampleLevel(clampS, q.uv, 0); float3 c = lens.w > 0 || mirr.x > 0 || lt[0].x>0 || lt[0].z>0 ? c0.rgb : together(c0, int2(q.h.xy), src4); if (post.x > 0) c += post.x * (src2.SampleLevel(clampS, q.uv, 0).rgb * .55 + src3.SampleLevel(clampS, q.uv, 0).rgb * .45); c *= post.z; if ((int)look.x == 1) c = tone(c * .94);
  float g = dot(c, float3(.2126, .7152, .0722)); c = max(0, lerp(g, c, post.y)); float2 e = q.uv - .5; c *= 1 - post.w * smoothstep(.25, .85, dot(e, e) * 2);
  if (fx.x > 0) { float2 d = (q.uv - fx.yz) * float2(size.x / size.y, 1); float a = atan2(d.y, d.x), r = length(d); float k = floor(a * 38), n = h21(float2(k, floor(sky.w * 12))), n2 = h21(float2(k + 7, 3 + floor(sky.w * 12))); float u = abs(frac(a * 38) - .5) * 2; float m = step(.45, n) * smoothstep(.28 + .30 * n2, .75 + .2 * n2, r) * smoothstep(1, .3, u); c = lerp(c, 1, m * fx.x); }
  c = lerp(c, 1, fx.w); c = c < .0031308 ? c * 12.92 : 1.055 * pow(abs(c), 1 / 2.4) - .055; c += (h21(q.h.xy) - .5) / 255; return float4(saturate(c), 1); }
