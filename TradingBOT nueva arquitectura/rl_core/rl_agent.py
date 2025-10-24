# rl_core/rl_agent.py

import os
import logging
import numpy as np
from typing import Dict, Any
from stable_baselines3 import PPO, DQN # <-- Importamos PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from .rl_environment import TradingEnv

class RLAgent:
    """
    Envoltorio para el Agente de Stable-Baselines3.
    Maneja el entrenamiento, la carga y la predicción (DQN o PPO).
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.logger = logging.getLogger(__name__)
        self.config = config['rl_params']
        self.model = None
        self.algorithm = self.config['algorithm'].upper() # 'PPO' o 'DQN'

    def train(self, env: TradingEnv):
        """Entrena un nuevo modelo desde cero."""
        
        vec_env = DummyVecEnv([lambda: env])
        
        policy = self.config['policy']
        timesteps = self.config['total_timesteps']
        model_path = self.config['model_save_path']
        tensorboard_log = self.config['tensorboard_log']
        
        self.logger.info(f"Iniciando entrenamiento del Agente {self.algorithm}...")
        
        if self.algorithm == 'PPO':
            self.model = PPO(
                policy,
                vec_env,
                verbose=1,
                tensorboard_log=tensorboard_log,
                n_steps=self.config['ppo_n_steps'],
                batch_size=self.config['ppo_batch_size'],
                n_epochs=self.config['ppo_n_epochs'],
                device="auto" # Usará GPU si está disponible
            )
        elif self.algorithm == 'DQN':
            self.model = DQN(
                policy,
                vec_env,
                verbose=1,
                tensorboard_log=tensorboard_log,
                learning_starts=1000,
                target_update_interval=500,
                buffer_size=50000,
                device="auto"
            )
        else:
            msg = f"Algoritmo '{self.algorithm}' no soportado."
            self.logger.error(msg)
            raise ValueError(msg)
            
        # --- ¡El entrenamiento ocurre aquí! ---
        self.model.learn(
            total_timesteps=timesteps, 
            log_interval=1
        )
        
        self.model.save(model_path)
        self.logger.info(f"Entrenamiento completado. Modelo guardado en {model_path}")

    def load_model(self):
        """Carga un modelo entrenado."""
        model_path = self.config['model_save_path']
        
        if not os.path.exists(model_path):
            self.logger.critical(f"No se encontró el modelo guardado en {model_path}")
            raise FileNotFoundError(model_path)
            
        if self.algorithm == 'PPO':
            self.model = PPO.load(model_path)
        elif self.algorithm == 'DQN':
            self.model = DQN.load(model_path)
        else:
            raise ValueError(f"Algoritmo '{self.algorithm}' no soportado.")
            
        self.logger.info(f"Agente RL ({self.algorithm}) cargado desde {model_path}")

    def predict(self, state: np.ndarray) -> int:
        """Pide al agente entrenado que tome una decisión (acción)."""
        if self.model is None:
            self.logger.error("El modelo no está cargado. Llama a load_model() primero.")
            return 0 # Acción por defecto: Mantener
            
        action, _states = self.model.predict(state, deterministic=True)
        return int(action)