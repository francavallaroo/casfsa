# Investment Web App

Base inicial de una app web responsive para tu analizador.

## Estructura
- `analizador_inversion_plus_v2.py`: motor de análisis en Python
- `backend/`: API FastAPI
- `frontend/`: interfaz React + Tailwind responsive

## Pasos

### 1) Copiá el analizador a la raíz
Este proyecto espera tener el archivo:
- `analizador_inversion_plus_v2.py`

ya ubicado en la carpeta raíz del proyecto.

### 2) Backend
```bash
cd backend
pip install -r requirements.txt
cd ..
uvicorn backend.main:app --reload
```

### 3) Frontend
```bash
cd frontend
npm install
npm run dev
```

## Flujo
- Frontend React manda `POST /analyze`
- FastAPI llama a `analyze_ticker(ticker)`
- devuelve JSON
- React renderiza cards responsive

## Próximos pasos recomendados
- gráfico de precio
- watchlist
- historial de tickers
- tema claro/oscuro
- selector de API URL por variable de entorno
