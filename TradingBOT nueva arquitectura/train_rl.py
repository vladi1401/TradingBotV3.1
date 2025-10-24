# train_rl.py

import sys
import os
import yaml
import logging
import pandas as pd
import warnings

# --- 1. Configuración de Path y Logging ---
# Este es el directorio principal del proyecto
dir_path = os.path.dirname(os.path.realpath(__file__))

# Añadimos el directorio principal al path (esto permite imports como 'from pyrobot...')
if dir_path not in sys.path:
    sys.path.append(dir_path)

try:
    # Usamos imports absolutos AHORA que el path principal está añadido
    from pyrobot.utils import setup_logging
    from rl_core.rl_processor import RLProcessor
    from rl_core.rl_environment import TradingEnv
    from rl_core.rl_agent import RLAgent
except ImportError as e:
    print(f"Error al importar módulos: {e}")
    print(f"Asegúrate de que 'pyrobot' y 'rl_core' están en: {dir_path}")
    sys.exit(1)

setup_logging()
logger = logging.getLogger(__name__)
warnings.filterwarnings('ignore')


def main():
    logger.info("--- INICIANDO ENTRENAMIENTO DEL AGENTE RL ---")
    
    # --- 2. Cargar Configuración ---
    try:
        with open(os.path.join(dir_path, 'config.yaml'), 'r') as f:
            config = yaml.safe_load(f)
        logger.info("Configuración 'config.yaml' cargada.")
    except Exception as e:
        logger.critical(f"Error al leer 'config.yaml': {e}", exc_info=True)
        sys.exit(1)

    # --- 3. Preparar Datos ---
    try:
        processor = RLProcessor(config)
        df_processed = processor.get_training_data()
    except Exception as e:
        logger.critical(f"Fallo al procesar los datos: {e}", exc_info=True)
        sys.exit(1)
        
    # --- 4. Crear Entorno ---
    logger.info("Creando entorno de RL...")
    env = TradingEnv(df_processed, config)

    # --- 5. Crear y Entrenar Agente ---
    agent = RLAgent(config)
    
    try:
        agent.train(env)
    except Exception as e:
        logger.critical(f"Ocurrió un error durante el entrenamiento: {e}", exc_info=True)
    
    logger.info("--- ENTRENAMIENTO FINALIZADO ---")

if __name__ == "__main__":
    main()