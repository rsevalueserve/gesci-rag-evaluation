# Sintaxis y versión recomendada usando uv
FROM ghcr.io/astral-sh/uv:python3.14-bookworm-slim

# Directorio de trabajo dentro del contenedor
WORKDIR /app

# Optimización de caché: copiar primero los archivos de dependencias
COPY pyproject.toml uv.lock ./

# Instalar dependencias sin instalar el proyecto raíz aún
RUN uv sync --frozen --no-install-project --no-dev

# Copiar el código fuente y resto del proyecto
COPY . .

# Sincronizar el proyecto completo
RUN uv sync --frozen --no-dev

# Variables de entorno de Python
ENV PATH="/app/.venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1

# Comando por defecto para ejecutar la aplicación
CMD ["uv", "run", "python", "-m", "retrieval"]
