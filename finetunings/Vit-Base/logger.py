# logger.py
from transformers import TrainerCallback

class VisualLogCallback(TrainerCallback):
    def __init__(self):
        self.latest_train_loss = 0.0

    def on_log(self, args, state, control, logs=None, **kwargs):
        if logs is None:
            return
        
        epoch = logs.get("epoch", 0)
        
        # 1. Se for log de passos de treino (contém 'loss' mas não 'eval_loss')
        if "loss" in logs and "eval_loss" not in logs:
            self.latest_train_loss = logs["loss"]
            lr = logs.get("learning_rate", 0)
            print(f"➔ [Iter.: {state.global_step:4d} | Epoch : {epoch:.2f}] Train Loss: {self.latest_train_loss:.4f} | LR: {lr:.2e}")
        
        # 2. Se for log de fechamento de época (contém 'eval_loss')
        elif "eval_loss" in logs:
            val_loss = logs["eval_loss"]
            f1_macro = logs.get("eval_f1_macro", 0)
            nsfw_recall = logs.get("eval_nsfw_recall", 0)
            
            print("\n" + "="*85)
            print(f"✨ [REPORT] Epoch {int(round(epoch)):02d} / Iter.: {state.global_step}")
            print(f"   • Train Loss:  {self.latest_train_loss:.4f}")
            print(f"   • Val Loss:    {val_loss:.4f}")
            print(f"   • F1-Macro:    {f1_macro:.4f}")
            print(f"   • Recall NSFW: {nsfw_recall:.4f}")
            print("="*85 + "\n")