# ⚽ Football Predictor System

Sistema avanzado de predicción de partidos de fútbol con detección automática de value bets.

---

## 🏗️ Arquitectura del Sistema

```
football_predictor/
├── config/
│   └── settings.py          # Ligas, parámetros, umbrales
├── data/
│   ├── fetcher.py            # Scrapers: football-data.co.uk, Understat
│   └── football.db           # SQLite (se genera automáticamente)
├── models/
│   ├── statistical.py        # Poisson, Dixon-Coles, ELO, Bayesiano
│   └── meta_model.py         # Ensemble stacker + calibración
├── analysis/
│   ├── value_detection.py    # EV, CLV, steam moves, scoring, Kelly, parlays
│   ├── context.py            # Lesiones, fatiga, forma reciente
│   └── backtesting.py        # ROI, yield, Brier, walk-forward
├── schedulers/
│   └── daily_scheduler.py   # Automatización diaria
├── reports/                  # Reportes JSON + TXT generados
├── pipeline.py               # PUNTO DE ENTRADA PRINCIPAL
└── requirements.txt
```

---

## 🚀 Instalación y Configuración

### 1. Requisitos previos
```bash
Python 3.10+ requerido
```

### 2. Instalar dependencias
```bash
pip install -r requirements.txt
```

### 3. Inicializar base de datos
```bash
python pipeline.py --init-db
```

### 4. Descargar datos históricos (primera vez ~5-10 min)
```bash
python pipeline.py --update-data
```

---

## 📖 Uso del Sistema

### Ejecutar pipeline completo diario
```bash
python pipeline.py --predict-today
```

### Predecir un partido específico
```bash
# Sin cuotas (solo probabilidades)
python pipeline.py --match Arsenal Chelsea --league premier_league

# Con cuotas de mercado (detecta value bets)
python pipeline.py --match Arsenal Chelsea --league premier_league \
    --odds 2.10 3.40 3.80 \
    --over25 1.85 2.05

# Con bankroll específico
python pipeline.py --match "Real Madrid" Barcelona --league laliga \
    --odds 2.30 3.50 3.10 \
    --over25 1.90 2.00 \
    --bankroll 5000
```

### Ligas soportadas (--league)
```
premier_league      LaLiga: laliga
bundesliga          Ligue 1: ligue1
eredivisie          Primeira Liga: primeira_liga
eliteserien         Saudi Pro League: saudi_league
champions_league    Europa League: europa_league
```

### Actualizar solo datos (sin predicción)
```bash
python pipeline.py --update-data
```

### Ejecutar backtesting
```bash
python pipeline.py --backtest --league premier_league
```

---

## 🔄 Automatización Diaria

### Opción A: APScheduler (recomendado)
```bash
# Mantiene el proceso vivo y ejecuta a las 7:00 AM cada día
python schedulers/daily_scheduler.py
```

### Opción B: Cron (Linux/macOS)
```bash
# Agregar al crontab con: crontab -e
# Actualizar datos a las 6:00 AM
0 6 * * * cd /ruta/al/proyecto && python pipeline.py --update-data

# Generar predicciones a las 6:30 AM  
30 6 * * * cd /ruta/al/proyecto && python pipeline.py --predict-today --no-update
```

### Opción C: Windows Task Scheduler
```powershell
# Crear tarea en Task Scheduler para ejecutar diariamente:
schtasks /create /tn "FootballPredictor" /tr "python C:\ruta\pipeline.py --predict-today" /sc daily /st 07:00
```

---

## 🤖 Modelos Implementados

| Modelo | Descripción |
|--------|-------------|
| **Poisson Clásico** | Distribución Poisson para distribución de goles |
| **Poisson + xG** | Poisson mejorado con expected goals |
| **Dixon-Coles** | Corrección para resultados de baja puntuación |
| **ELO Dinámico** | Ratings adaptativos con ventaja local |
| **Bayesiano** | Actualización continua ataque/defensa (Gamma-Poisson) |
| **Monte Carlo** | 10,000 simulaciones de partido por análisis |
| **Meta-Modelo** | XGBoost ensemble sobre predicciones de modelos base |
| **Shot Quality** | Modelo de calidad de tiro basado en posición/ángulo |

---

## 📊 Mercados Analizados

- **1X2** — Resultado final
- **Over/Under** — 0.5, 1.5, 2.5, 3.5 goles
- **BTTS** — Ambos equipos anotan
- **Marcador exacto** — Top 10 más probables
- **Asian Handicap** — Estimación aproximada

---

## 💰 Gestión de Bankroll

El sistema usa **Quarter Kelly** (Kelly fraccional al 25%) por defecto:
- Máximo 5% por apuesta del bankroll
- Mínimo 0.5% por apuesta

Ajustar en `config/settings.py`:
```python
KELLY_CONFIG = {
    "fraction": 0.25,      # 0.25 = Quarter Kelly (conservador)
    "max_stake_pct": 0.05,  # Máximo 5% bankroll por apuesta
}
```

---

## 📈 Sistema de Scoring

| Grado | Puntuación | Acción recomendada |
|-------|-----------|---------------------|
| **A+** | 85-100 | Stake alto |
| **A**  | 70-84  | Stake medio |
| **B**  | 55-69  | Stake bajo |
| **C**  | 40-54  | Stake mínimo o evitar |

---

## 🔧 Fuentes de Datos

| Fuente | Datos | Método |
|--------|-------|--------|
| football-data.co.uk | Resultados históricos + cuotas B365 | CSV directo |
| Understat | Expected Goals (xG) por equipo | HTML scraping |
| Transfermarkt | Lesiones y suspensiones | HTML scraping |

---

## 🔍 Ejemplo de Salida

```
=================================================================
  ARSENAL vs CHELSEA
  Premier League | 2024-04-06
=================================================================

📈 PROBABILITIES
  Home win:   52.3%
  Draw:       24.1%
  Away win:   23.6%

⚽ EXPECTED GOALS
  λ home = 1.72
  λ away = 1.18

🎲 MARKETS
  Over 2.5:  58.4% | Under 2.5: 41.6%
  BTTS Yes:  61.2% | BTTS No:   38.8%

💰 VALUE BETS DETECTED (2)
-----------------------------------------------------------------
  [A] 1X2 → home @ 2.10
       Model: 52.3% | Market: 47.6% | EV: +9.8%
       Stake: 2.1% = £21 | Score: 74.5/100

  [B] OU_2.5 → over2.5 @ 1.85
       Model: 58.4% | Market: 54.1% | EV: +7.9%
       Stake: 1.2% = £12 | Score: 61.2/100
```

---

## ⚠️ Descargo de Responsabilidad

Este sistema es una herramienta de análisis estadístico y educación. Las apuestas deportivas conllevan riesgo de pérdida económica. Ningún modelo puede garantizar beneficios. Apuesta siempre de forma responsable.

---

## 🔧 Mejoras Futuras

1. **Más fuentes de datos**: Integrar FBref para estadísticas avanzadas de jugadores
2. **Modelo de jugadores**: Impacto individual de jugadores clave (xG por jugador)
3. **Odds en tiempo real**: Scraping de odds dinámicas (Bet365, Pinnacle)
4. **Interfaz web**: Dashboard Flask/FastAPI con visualizaciones
5. **Telegram bot**: Alertas automáticas cuando se detecta un A+ bet
6. **Base de datos de partidos**: Ampliar a más de 10 temporadas históricas
7. **Modelo de alineaciones**: Analizar impacto de la alineación confirmada
