# 🎮🎙️ Mando de Voz de Baja Latencia para Videojuegos Emulados de PS2 (XInput)

Controlador de videojuegos de baja latencia accionado mediante sonidos no verbales (vocales sostenidas y silbidos), diseñado como una interfaz accesible y de manos libres. El sistema emula un mando virtual **Xbox 360 (XInput)**, lo que lo hace compatible de forma nativa con cualquier emulador de PlayStation 2 (como **PCSX2**) y videojuegos de PC.

---

## 📋 Descripción General

El reconocimiento tradicional de comandos hablados introduce una latencia inaceptable para juegos de acción y depende del idioma. Este proyecto utiliza **procesamiento digital de señales (DSP)** en tiempo real sobre sonidos no verbales para lograr una respuesta rápida y continua:

* **Dirección analógica (Stick Izquierdo, Eje X):** Controlada de forma continua mediante la frecuencia de un silbido en escala logarítmica.
* **Botones de acción (5 botones):** Accionados mediante el reconocimiento de las vocales sostenidas **a, e, i, o, u**.

### ✨ Características Principales
* **Baja Latencia Algorítmica:** Uso de ventana Hann deslizante ($L = 2048$ muestras) con salto reducido ($H = 512$ muestras, 75% de solapamiento) a $f_s = 44\,100\text{ Hz}$, logrando tiempos de confirmación de **~23 ms** para activación y **~35 ms** para liberación, con un costo de CPU de apenas **0,262 ms** por salto.
* **Robustez Acústica:** Filtro FIR de pre-énfasis ($\alpha = 0,85$) para compensar la atenuación de agudos del micrófono, extracción de cepstrum compacto en escala mel (18 filtros, 7 coeficientes DCT) y clasificación por distancia coseno invariante al volumen.
* **Detección Precisa de Silbidos:** Análisis de concentración espectral ($\pm 4$ bins), interpolación parabólica y filtro anti-vocal basado en autocorrelación para evitar falsos positivos con vocales agudas.
* **Calibración Personalizada:** Flujo de calibración guiado por usuario y micrófono con validación automática y almacenamiento de perfiles en formato JSON (`PROFILE_VERSION = 5`).
* **Coexistencia Híbrida:** Soporte paralelo con un puente físico PS2–Arduino (`ps2_bridge.py`).

---

## 🏗️ Arquitectura del Sistema

```text
Micrófono (44.1 kHz) ──▶ Búfer Deslizante (L=2048, H=512)
                              │
        ┌─────────────────────┴─────────────────────┐
        ▼                                           ▼
[ Rama de Silbido ]                         [ Rama de Vocales ]
 • FFT 4096 + Ventana Hann                   • Pre-énfasis (α=0.85) + FFT 4096
 • Concentración espectral (±4 bins)         • Banco Mel (18) + Log + DCT (7)
 • Filtro anti-vocal (Autocorrelación)       • Normalización L2 + Distancia Coseno
 • Mapeo log + Zona muerta + Suavizado IIR   • Histéresis ON/OFF (Schmitt discreto)
        │                                           │
        ▼                                           ▼
 Stick Izquierdo (Eje X)                    Botones (A, X, B, Y, RB)
        └─────────────────────┬─────────────────────┘
                              ▼
             Mando Virtual Xbox 360 (vgamepad)
                              │
                              ▼
             Emulador PS2 (PCSX2 → DualShock 2)
```

---

## 🎮 Mapeo de Controles por Defecto

Aunque los botones son totalmente reasignables desde la configuración del emulador, el mapeo base (pensado inicialmente para *Need for Speed*) es el siguiente:

| Entrada de Voz | Mando Xbox 360 (XInput) | Equivalente DualShock 2 | Acción Sugerida |
| :--- | :--- | :--- | :--- |
| **Silbido (grave / agudo)** | Stick Izq. (Eje X) | Stick Izquierdo | Dirección |
| **Vocal `aaa`** | Botón `A` | Cruz (`✕`) | Acelerar |
| **Vocal `eee`** | Botón `X` | Cuadrado (`□`) | Frenar |
| **Vocal `ooo`** | Botón `B` | Círculo (`○`) | Ralentizar |
| **Vocal `iii`** | Botón `Y` | Triángulo (`△`) | Nitro |
| **Vocal `uuu`** | Botón `RB` | `R1` | Extra |

---

## ⚙️ Requisitos e Instalación

### 1. Requisitos del Sistema
* **Sistema Operativo:** Windows 10 / 11 (requerido para el controlador virtual XInput).
* **Python:** Versión 3.8 o superior.
* **Controlador Virtual:** [ViGEmBus](https://github.com/nefarius/ViGEmBus) instalado en el sistema (necesario para que `vgamepad` emule el mando de Xbox 360).

### 2. Instalación de Dependencias
Clona el repositorio e instala las librerías de Python necesarias:

```bash
git clone https://github.com/tu-usuario/mando-voz-ps2.git
cd mando-voz-ps2
pip install numpy sounddevice vgamepad pyserial
```

---

## 🚀 Uso

### Ejecución del Mando de Voz
Ejecuta el script principal para iniciar el reconocimiento y la emulación del mando:

```bash
python controlv2_nfs.py
```

* **Primera ejecución / Calibración:** Si no existe un archivo `perfil_voz.json` válido, el sistema te guiará para grabar muestras de 2,5 segundos por cada vocal (`a, e, i, o, u`) y tus rangos de silbido grave ($f_l$) y agudo ($f_h$).
* **Configuración en PCSX2:** Abre el emulador, dirígete a `Ajustes > Mandos > Puerto 1`, selecciona **XInput** como fuente y mapea los ejes y botones según la tabla superior.

### Uso Conjunto con Mando Físico PS2 (Opcional)
Si dispones del puente físico PS2–Arduino conectado por puerto serie (`COM3` a `115200` baudios), puedes ejecutar:

```bash
iniciar_mando_ps2.bat
```
*(Nota: El sistema operativo reconocerá ambos controladores como dispositivos XInput independientes).*

---

## 📊 Resultados de Verificación (Pruebas Sintéticas)

* **Separación en calibración sintética:** 100% entre las 5 vocales.
* **Precisión bajo perturbaciones** (variaciones de amplitud de 10x, distintos tonos $f_0$ y desplazamiento de formantes $\pm 7\%$): **93,3%** ($42/45$ aciertos).
* **Detección de silbidos** (con vibrato $\pm 20\text{ Hz}$ y ruido de aire): **100%** ($5/5$ detectados, 0 falsos positivos).
* **Rendimiento:** $0,262\text{ ms}$ de tiempo de cómputo por bloque frente a un presupuesto de $11,6\text{ ms}$ (~2,2% de uso de CPU).

---

## 👥 Autores

* **Caso Nuñez Alexander Johann**
* **Larico Cueva Angel Benjamin**
* **Parizaca Condori Michael Adbel**
* **Torres Amau Arnold Bily**

**Institución:** Universidad Nacional de San Agustín (UNSA)