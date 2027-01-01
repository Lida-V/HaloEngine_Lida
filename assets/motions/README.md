# Bundled Motions (`assets/motions/`)

This folder contains the motion clips bundled with LidaHaloEngine and the
prop mesh `PROP_sword.json`. The library index is `index.json`.

## Sources & Terms

| ID | Count | Description | License |
|---|---|---|---|
| `K001`–`K004` | 4 | Martial arts (roundhouse kick, punch combo, front kick, stance) | App [LICENSE](../../LICENSE) |
| `P001`–`P005` | 5 | Signature poses (look back, hands on cheeks, peace sign, turn, cat paws) | App [LICENSE](../../LICENSE) |
| `S001`–`S005` & `PROP_sword` | 6 | Sword stances, slashes, thrusts, and sword prop geometry | App [LICENSE](../../LICENSE) |
| `packs/sports/` (`SP_*`) | 4 | Sports motions (`SP_shield_a`, `SP_shield_b`, `SP_throw_in`, `SP_turn_trap`) | **CC BY 4.0** (attribution required) |

### External Motion Pack: `packs/sports/` (CC BY 4.0)

`packs/sports/` is adapted from [Booca All Sports](https://github.com/marcohildebrandmh-ops/booca-all-sports) (booca.org) under **CC BY 4.0**. Commercial use is allowed, **provided you include attribution when publishing works that use these motions**:

> Motions: Booca All Sports, booca.org, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), changed

- List packs: `python -m halo.motion_import --list`
- Video exports automatically write `<name>.credits.txt` when required.
- Not affiliated with or endorsed by Booca, Inc. Booca's name and logo are excluded from CC BY 4.0.

---

# 同梱モーション（`assets/motions/`）

このフォルダには、LidaHaloEngine に同梱されるモーションと剣の形（`PROP_sword.json`）が入っています。一覧は `index.json` です。

| ID | 本数 | 内容 | 利用条件 |
|---|---|---|---|
| `K001`〜`K004` | 4 | 格闘（回し蹴り・パンチ連撃・前蹴り・構え） | 本体の [LICENSE](../../LICENSE) に従う |
| `P001`〜`P005` | 5 | 決めポーズ（振り返り・頬に両手・ピース・振り向き・猫の手） | 本体の [LICENSE](../../LICENSE) に従う |
| `S001`〜`S005`・`PROP_sword` | 6 | 剣の構え・斬り・突きと剣の形 | 本体の [LICENSE](../../LICENSE) に従う |
| `packs/sports/`（`SP_*`） | 4 | スポーツ（`SP_shield_a`・`SP_shield_b`・`SP_throw_in`・`SP_turn_trap`） | **CC BY 4.0**（公開時に出典表示が必要） |

### 外部パック `packs/sports/`（CC BY 4.0）

`packs/sports/` は [Booca All Sports](https://github.com/marcohildebrandmh-ops/booca-all-sports)（booca.org）の動きを Halo 形式に変換したものです。商用利用は可能ですが、**これらの動きを使った作品を公開するときは下記の出典表示が必要です**。

> Motions: Booca All Sports, booca.org, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/), changed

- 一覧確認：`python -m halo.motion_import --list`
- 動画書き出し時に必要な場合は `<名前>.credits.txt` を自動出力します。
- Booca の名前とロゴは CC BY 4.0 の対象外です。LidaHaloEngine は Booca, Inc. と提携していません。
