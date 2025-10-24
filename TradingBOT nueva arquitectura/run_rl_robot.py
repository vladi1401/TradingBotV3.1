# run_rl_robot.py

import sys
import os
import time
import yaml
import logging
import numpy as np
import pandas as pd
from datetime import datetime

# --- 1. Configuración de Path y Logging ---
dir_path = os.path.dirname(os.path.realpath(__file__))
if dir_path not in sys.path:
    sys.path.append(dir_path)

try:
    from pyrobot.utils import setup_logging
    from pyrobot.broker import PyRobot
    from pyrobot.exceptions import ConnectionError, OrderError
    from rl_core.rl_processor import RLProcessor
    from rl_core.rl_agent import RLAgent
    import MetaTrader5 as mt5
except ImportError as e:
    print(f"Error al importar módulos: {e}")
    print(f"Asegúrate de que 'pyrobot' y 'rl_core' están en: {dir_path}")
    sys.exit(1)

setup_logging()
logger = logging.getLogger(__name__)


class LiveBot:
    """Orquesta el bot de RL en vivo."""
    
    def __init__(self, config):
        self.config = config
        self.bot_cfg = config['trading']
        self.feature_cfg = config['features']
        
        # --- Cargar Agente y Procesador ---
        self.agent = RLAgent(config)
        self.agent.load_model()
        self.processor = RLProcessor(config) 
        
        # --- Conectar Broker ---
        mt5_cfg = config['mt5_credentials']
        login = int(os.environ.get('MT5_LOGIN', mt5_cfg['default_login']))
        password = os.environ.get('MT5_PASS', mt5_cfg['default_pass'])
        server = os.environ.get('MT5_SERVER', mt5_cfg['default_server'])
        
        # ¡IMPORTANTE! El apalancamiento/riesgo ahora se lee de la config
        # Asegúrate de tener 'leverage' en tu config.yaml (ej. 0.1 para 10%)
        # Si no, usa un valor por defecto seguro.
        leverage = self.config.get('leverage', 0.1) 
        
        self.broker = PyRobot(login, password, server, leverage=leverage)
        self.broker.initial_connection()
        
        self.ticker = self.bot_cfg['ticker']
        self.interval = getattr(mt5, self.bot_cfg['interval_mt5'])
        
        self.current_position = 0 
        self.last_time = None
        
        self.sync_state()

    def sync_state(self):
        """Sincroniza el estado del bot con el broker al inicio."""
        try:
            positions = self.broker.get_portfolio_pos_time()
            if positions and self.ticker in positions:
                pos_type = positions[self.ticker]['PosType']
                self.current_position = 1 if pos_type == 1 else -1
                logger.info(f"Estado sincronizado. Posición actual: {self.current_position}")
            else:
                self.current_position = 0
                logger.info("Estado sincronizado. Sin posición abierta.")
        except Exception as e:
            logger.error(f"Error al sincronizar estado: {e}", exc_info=True)
            self.current_position = 0

    def get_live_data(self) -> pd.DataFrame:
        """Obtiene y procesa las últimas velas del broker."""
        
        max_window = max(self.feature_cfg['momentum_windows'])
        candles_to_fetch = max_window + 200 # Buffer
        
        try:
            rates = mt5.copy_rates_from_pos(self.ticker, self.interval, 0, candles_to_fetch)
            if rates is None or len(rates) == 0:
                logger.warning(f"No se pudieron obtener datos para {self.ticker}")
                return pd.DataFrame()
                
            data = pd.DataFrame(rates)
            data['time'] = pd.to_datetime(data['time'], unit='s')
            data = data.set_index('time')
            data = data.drop(['tick_volume', 'real_volume', 'spread'], axis=1, errors='ignore')
            
            processed_data = self.processor.calculate_features(data)
            processed_data = processed_data.dropna()
            
            return processed_data
            
        except Exception as e:
            logger.error(f"Error en get_live_data: {e}", exc_info=True)
            return pd.DataFrame()
            
    def run(self):
        """Inicia el bucle principal del bot."""
        logger.info(f"--- BOT RL INICIADO --- Operando {self.ticker} ---")
        try:
            while True:
                actual_time = datetime.now().minute
                if actual_time != self.last_time:
                    if self.broker.market_open and self.broker.liquidity_hours:
                        
                        start_cycle = time.time()
                        logger.info(f"Iniciando ciclo: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
                        
                        # Sincronizar estado en cada ciclo (más seguro)
                        self.sync_state()
                        
                        # --- 1. Obtener Estado ---
                        live_data = self.get_live_data()
                        if live_data.empty:
                            time.sleep(5)
                            continue
                            
                        last_indicators = live_data.drop(columns=['open', 'high', 'low', 'close']).iloc[-1].values
                        state = np.append(last_indicators, self.current_position).astype(np.float32)

                        # --- 2. Pedir Acción al Agente ---
                        action = self.agent.predict(state) # 0=Hold, 1=Buy, 2=Sell

                        # --- 3. Ejecutar Acción ---
                        self.execute_action(action)
                        
                        self.last_time = actual_time
                        logger.info(f"Ciclo completado en: {time.time() - start_cycle:.2f}s")
                        
                time.sleep(1)
                
        except KeyboardInterrupt:
            logger.info("--- Interrupción de teclado. Apagando... ---")
        except Exception as e:
            logger.critical(f"¡¡ERROR INESPERADO!!: {e}", exc_info=True)
        finally:
            self.broker.shutdown()
            logger.info("--- BOT RL APAGADO ---")

    def execute_action(self, action: int):
        """
        Convierte la decisión del agente en órdenes de broker.
        ¡¡AQUÍ ES DONDE SE EJECUTAN LAS ÓRDENES!!
        """
        try:
            if action == 1: # === ACCIÓN: COMPRAR ===
                if self.current_position == 0:
                    logger.info("ACCIÓN: Abrir COMPRA")
                    self.broker.open_market_order(self.ticker, mt5.ORDER_TYPE_BUY)
                    self.current_position = 1
                elif self.current_position == -1:
                    logger.info("ACCIÓN: Cerrar VENTA y abrir COMPRA")
                    self.broker.close_position_by_ticker(self.ticker)
                    self.broker.open_market_order(self.ticker, mt5.ORDER_TYPE_BUY)
                    self.current_position = 1
                else: # Ya está comprado
                    logger.info("ACCIÓN: Mantener COMPRA")
            
            elif action == 2: # === ACCIÓN: VENDER ===
                if self.current_position == 0:
                    logger.info("ACCIÓN: Abrir VENTA")
                    self.broker.open_market_order(self.ticker, mt5.ORDER_TYPE_SELL)
                    self.current_position = -1
                elif self.current_position == 1:
                    logger.info("ACCIÓN: Cerrar COMPRA y abrir VENTA")
                    self.broker.close_position_by_ticker(self.ticker)
                    self.broker.open_market_order(self.ticker, mt5.ORDER_TYPE_SELL)
                    self.current_position = -1
                else: # Ya está vendido
                    logger.info("ACCIÓN: Mantener VENTA")
            
            else: # === ACCIÓN: MANTENER ===
                logger.info(f"ACCIÓN: MANTENER (Posición actual: {self.current_position})")
                
        except (OrderError, ConnectionError) as e:
            logger.error(f"Error al ejecutar acción: {e}", exc_info=True)
            # No cambiamos self.current_position si la orden falla


if __name__ == "__main__":
    try:
        with open(os.path.join(dir_path, 'config.yaml'), 'r') as f:
            config = yaml.safe_load(f)
    except Exception as e:
        logger.critical(f"Error al leer 'config.yaml': {e}", exc_info=True)
        sys.exit(1)
        
    bot = LiveBot(config)
    bot.run()