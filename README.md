# EspectroLab

Aplicação Python/Streamlit para análise espectroscópica e termogravimétrica
(FTIR, Raman, DRX e TGA), com detecção automática de bandas/eventos,
comparação entre amostras, razão entre janelas e geração de laudos em PDF.

## Instalação

```bash
uv sync            # ou: pip install -e ".[dev]"
uv run streamlit run app.py --server.port 8501
```

Abra http://localhost:8501.

## Fluxo por técnica

1. **Seleção** — escolha a técnica na tela inicial (FTIR, Raman, DRX ou TGA).
2. **Carregamento** — faça upload de CSV/TXT/XLSX/XY ou cole dados manuais.
   Para TGA o parser reconhece tanto o formato EN-US (`,` + `.`) quanto
   PT-BR (`;` + `,` decimal, com ou sem BOM).
3. **Pré-processamento** — ajuste suavização (Savitzky–Golay) e baseline (ALS)
   na barra lateral.
4. **Detecção** — picos (FTIR/Raman/DRX) ou onsets de perda de massa (TGA).
5. **Exportação** — CSV do espectro, CSV de eventos, PNG e laudo PDF.

## Parâmetros de detecção

| Parâmetro | Significado | Padrão (TGA) |
|-----------|-------------|--------------|
| Proeminência mín. | altura mínima de um pico/evento sobre o ruído | 100 (espectral) / 0.05 (TGA, em %/°C de DTG) |
| Distância mín. (pts) | separação mínima entre picos/eventos | 10 |
| Perda mín. massa (%) | TGA: filtra quedas bruscas (>= X% entre patamares) | 3.0 |

> Os onsets TGA são inferência algorítmica (derivada −dm/dT + tangente de
> onset). Confirmar com especialista antes de laudo final.

## Laudo PDF

O laudo estruturado inclui: cabeçalho (logotipo + laboratório), identificação
da amostra, condições do ensaio, gráfico, tabela de resultados e observações.
Na aba Comparação, lista as amostras comparadas. A seção "Parâmetros de
processamento" registra o hash SHA-256 do arquivo original e os parâmetros
usados, para reprodutibilidade.

## Estrutura

```
espectrolab/
  io.py          # Spectrum + parsers (FTIR/Raman/DRX/TGA)
  analysis.py    # detect_peaks, match_phases, detect_onsets
  preprocessing.py # suavização/baseline (técnica-agnóstico)
  viz.py         # figuras Plotly + matplotlib
  techniques/    # backends por técnica (eixos, padrões)
  report.py      # geração de laudo PDF
ui/              # views Streamlit (individual, comparison, ratio)
tests/           # testes unitários + smoke (AppTest)
```

## Testes

```bash
uv run pytest -q
```
