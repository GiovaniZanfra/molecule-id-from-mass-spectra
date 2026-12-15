# Corrida pela medalha — CASMI26 (14/12/2026)

Cópia versionada dos scripts que geraram as variantes A–E sobre o notebook público de 0,532
(`banany338/casmi26-0-532-explained-small-experiments`). O trabalho roda em `artifacts/kaggle/medal/`,
que guarda também os notebooks baixados (`upstream/`), os pacotes `var_*` e os logs `out_*`, fora do git.

| Arquivo | O que é |
|---|---|
| `build.py` | gera `var_a`..`var_e` a partir de `upstream/` (rode em `artifacts/kaggle/medal/`) |
| `exclude_cell.py` | célula de exclusão dos 250 `enveda-np-examples` (proteção `library_max >= 0.90`) |
| `check.py` | baixa e resume o log de um kernel |
| `writeup.md`, `writeup_pipeline.png` | writeup para o Kaggle (publicar só depois do prazo) |

Score público: A 0,535 · B 0,526 · C 0,530 · D 0,535 · E 0,535. Finais: A (`59835977`) e D (`59839980`).
Prompt genérico do processo: `prompts/70_medalha.md`.
