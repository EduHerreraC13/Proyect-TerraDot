# data/

Aquí va la **data oficial de la competencia**. No se sube a GitHub (las bases no permiten redistribuirla y está en el `.gitignore`), así que hay que bajarla de Kaggle antes de ejecutar nada. Sin estos archivos el notebook falla con `FileNotFoundError: train.npz`.

Debe quedar así:

```text
data/
├── train.npz              (~110 MB)
├── test.npz               (~1.4 MB)
├── static.npz             (~10 KB)
└── sample_submission.csv  (~26 MB)
```

## Opción A · Descarga manual (sin instalar nada)

1. Entra a la competencia en Kaggle → pestaña **Data** → **Download All**.
2. Descomprime el zip y copia los 4 archivos dentro de esta carpeta `data/`.

## Opción B · Con la API de Kaggle (recomendada)

Todos los comandos se ejecutan **desde la raíz del repositorio**. Escribe los comandos tal cual: no uses `<` `>` ni la URL de la competencia; el identificador es solo `hackathon-ia-pucp-2026`.

**Paso 0 · Requisito.** Tener una cuenta de Kaggle y haber **aceptado las reglas** en la página de la competencia.

**Paso 1 · Instalar la API** (una sola vez):

```bash
python -m pip install kaggle
```

En Windows puede aparecer el aviso *"kaggle.exe is installed in ... which is not on PATH"*. Es normal e inofensivo: por eso **siempre se escribe `python -m kaggle`** y nunca `kaggle` a secas (que daría `command not found`).

**Paso 2 · Iniciar sesión** (una sola vez por computadora):

```bash
python -m kaggle auth login
```

Se abre el navegador; acepta el permiso. La terminal responderá `You are now logged in as [tu_usuario]`. No hace falta crear ningún archivo `kaggle.json` ni token.

**Paso 3 · Descargar** (guarda un zip de ~113 MB en `data/`):

| Terminal | Comando |
|---|---|
| PowerShell | `python -m kaggle competitions download -c hackathon-ia-pucp-2026 -p .\data` |
| Git Bash, Linux, macOS | `python -m kaggle competitions download -c hackathon-ia-pucp-2026 -p data/` |

**Paso 4 · Descomprimir.** Esta versión funciona igual en **cualquier terminal** porque usa Python:

```bash
python -m zipfile -e data/hackathon-ia-pucp-2026.zip data/
```

Alternativas propias de cada terminal:

| Terminal | Comando |
|---|---|
| PowerShell | `Expand-Archive -Path .\data\hackathon-ia-pucp-2026.zip -DestinationPath .\data -Force` |
| Git Bash, Linux, macOS | `unzip -o data/hackathon-ia-pucp-2026.zip -d data/` |

`Expand-Archive` existe **solo en PowerShell**: en Git Bash da `command not found`.

**Paso 5 · Verificar** que están los 4 archivos:

```bash
python -c "import os; [print(f, 'OK' if os.path.exists('data/'+f) else 'FALTA') for f in ['train.npz','test.npz','static.npz','sample_submission.csv']]"
```

Debe imprimir `OK` cuatro veces. Después puedes borrar `data/hackathon-ia-pucp-2026.zip` para ahorrar espacio.

## Errores frecuentes

| Mensaje | Causa y solución |
|---|---|
| `kaggle: command not found` | Escribe `python -m kaggle ...` en lugar de `kaggle ...`. |
| `No such file or directory` tras pegar un comando con `<...>` | En las guías, `<algo>` significa "reemplaza esto" y **no se escribe**. En bash, `<` redirige archivos. Usa el comando tal cual de esta página. |
| `Expand-Archive: command not found` | Estás en Git Bash; ese comando es de PowerShell. Usa el Paso 4 con `python -m zipfile` o `unzip`. |
| `Authentication required` o `401` | Ejecuta `python -m kaggle auth login`. |
| `403 Forbidden` o mensaje de reglas | Acepta las reglas de la competencia en su página web y repite la descarga. |
| `FileNotFoundError: train.npz` en el notebook | Los archivos no están directamente en `data/` (revisa que no hayan quedado en una subcarpeta). Repite el Paso 5. |
