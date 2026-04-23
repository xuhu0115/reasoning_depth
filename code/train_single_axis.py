import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import json
import argparse
from pathlib import Path
from datetime import datetime
import numpy as np
import matplotlib.pyplot as plt
import wandb
import pandas as pd
import re

from model import create_model
from dataset import create_dataloaders

class SingleAxisExperiment:
    """单轴校准实验管理器（修复版）"""
    
    def __init__(
        self,
        train_path: str,
        test_path: str,
        output_dir: str,
        device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
        wandb_project: str = "Coverage–Depth–Capacity bottleneck-v6.0",
        wandb_mode: str = "offline",
    ):
        self.train_path = train_path
        self.test_path = test_path
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.device = torch.device(device)
        self.wandb_project = wandb_project
        self.wandb_mode = wandb_mode
        print(f"使用设备：{self.device}")
        print(f"WandB Project: {wandb_project}")
    
    def init_wandb(self, experiment_type: str, config: dict, run_name: str = None, tags: list = None):
        """初始化 WandB 运行"""
        tags = tags or []
        run_name = run_name or f"{experiment_type}_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        
        wandb.init(
            project=self.wandb_project,
            mode=self.wandb_mode,
            name=run_name,
            config=config,
            tags=[experiment_type, "single_axis"] + tags,
            reinit=True
        )
        
        wandb.log({
            "train_path": self.train_path,
            "test_path": self.test_path,
            "device": str(self.device)
        })
        
        return {"run_name": wandb.run.name, "run_id": wandb.run.id}
    
    def train_epoch(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        optimizer: optim.Optimizer,
        criterion: nn.Module,
    ) -> tuple:
        """训练一个 epoch"""
        model.train()
        total_loss = 0
        total_correct = 0
        total_tokens = 0
        
        for batch in train_loader:
            input_ids = batch['input_ids'].to(self.device)
            labels = batch['labels'].to(self.device)
            
            optimizer.zero_grad()
            
            outputs = model(input_ids, use_causal_mask=True)
            
            loss = criterion(
                outputs.reshape(-1, outputs.size(-1)),
                labels.reshape(-1)
            )
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            
            predictions = outputs.argmax(dim=-1)
            mask = labels != -100
            correct = (predictions[mask] == labels[mask]).sum().item()
            total_correct += correct
            total_tokens += mask.sum().item()
        
        train_acc = total_correct / max(total_tokens, 1)
        avg_loss = total_loss / len(train_loader)
        
        return train_acc, avg_loss
    
    def _decode_tokens(self, token_ids: list, id2char: dict) -> str:
        decoded = []
        for idx in token_ids:
            char = id2char.get(int(idx))
            if char is None or char in ['<pad>', '<sos>']:
                continue
            if char == '<eos>':
                break
            decoded.append(char)
        return ''.join(decoded)
    
    def _extract_answers(self, pred_text: str, n_chains: int) -> list:
        matches = re.findall(r'\?:\s*(\d+)', pred_text)
        answers = []
        for i in range(n_chains):
            if i < len(matches):
                answers.append(int(matches[i]))
            else:
                answers.append(-1)
        return answers

    def evaluate_teacher_forced(
        self,
        model: nn.Module,
        test_loader: DataLoader,
        criterion: nn.Module,
    ) -> tuple:
        """Teacher forcing 验证集损失与 token 准确率"""
        model.eval()
        total_correct = 0
        total_tokens = 0
        total_loss = 0
        
        with torch.no_grad():
            for batch in test_loader:
                input_ids = batch['input_ids'].to(self.device)
                labels = batch['labels'].to(self.device)

                outputs = model(input_ids, use_causal_mask=True)
                loss = criterion(
                    outputs.reshape(-1, outputs.size(-1)),
                    labels.reshape(-1)
                )
                predictions = outputs.argmax(dim=-1)
                mask = labels != -100
                correct = (predictions[mask] == labels[mask]).sum().item()

                total_loss += loss.item()
                total_correct += correct
                total_tokens += mask.sum().item()
        
        return total_correct / max(total_tokens, 1), total_loss / len(test_loader)

    def generate_target(
        self,
        model: nn.Module,
        prompt_ids: torch.Tensor,
        max_new_tokens: int,
        eos_token_id: int,
    ) -> list:
        """基于 prompt 自回归生成 target"""
        generated = prompt_ids.unsqueeze(0).to(self.device)

        with torch.no_grad():
            for _ in range(max_new_tokens):
                outputs = model(generated, use_causal_mask=True)
                next_token = outputs[:, -1, :].argmax(dim=-1, keepdim=True)
                generated = torch.cat([generated, next_token], dim=1)

                if next_token.item() == eos_token_id:
                    break

        return generated[0, prompt_ids.size(0):].tolist()

    def evaluate_generation(
        self,
        model: nn.Module,
        test_loader: DataLoader,
        tokenizer: dict,
        save_path: Path = None,
    ) -> dict:
        """自回归生成评估，并记录每个样本每条链的结果"""
        model.eval()
        id2char = {v: k for k, v in tokenizer.items()}
        eos_token_id = tokenizer['<eos>']

        sample_records = []
        total_samples = 0
        correct_samples = 0
        total_chains = 0
        correct_chains = 0

        for batch in test_loader:
            batch_size = len(batch['constants'])
            for i in range(batch_size):
                prompt_len = batch['prompt_length'][i]
                target_len = batch['target_length'][i]
                prompt_ids = batch['prompt_ids'][i][:prompt_len]
                predicted_ids = self.generate_target(
                    model,
                    prompt_ids,
                    max_new_tokens=target_len + 5,
                    eos_token_id=eos_token_id
                )

                predicted_text = self._decode_tokens(predicted_ids, id2char)
                expected_text = batch['target_text'][i]
                expected_constants = batch['constants'][i]
                predicted_constants = self._extract_answers(predicted_text, len(expected_constants))

                expected_chains = expected_text.split(',')
                predicted_chains = predicted_text.split(',') if predicted_text else []
                chain_records = []

                for chain_idx, expected_constant in enumerate(expected_constants):
                    predicted_constant = predicted_constants[chain_idx]
                    is_correct = predicted_constant == expected_constant
                    correct_chains += int(is_correct)
                    total_chains += 1
                    chain_records.append({
                        "chain_index": chain_idx,
                        "expected_chain": expected_chains[chain_idx] if chain_idx < len(expected_chains) else "",
                        "predicted_chain": predicted_chains[chain_idx] if chain_idx < len(predicted_chains) else "",
                        "expected_constant": expected_constant,
                        "predicted_constant": predicted_constant,
                        "is_correct": is_correct,
                    })

                is_sample_correct = predicted_constants == expected_constants
                correct_samples += int(is_sample_correct)
                total_samples += 1

                sample_records.append({
                    "sample_id": batch['sample_id'][i],
                    "input_text": batch['input_text'][i],
                    "expected_target": expected_text,
                    "predicted_target": predicted_text,
                    "expected_constants": expected_constants,
                    "predicted_constants": predicted_constants,
                    "sample_correct": is_sample_correct,
                    "chains": chain_records,
                })

        metrics = {
            "sample_accuracy": correct_samples / max(total_samples, 1),
            "chain_accuracy": correct_chains / max(total_chains, 1),
            "num_samples": total_samples,
        }

        if save_path is not None:
            save_path.parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, 'w', encoding='utf-8') as f:
                json.dump(
                    {
                        "metrics": metrics,
                        "samples": sample_records,
                    },
                    f,
                    ensure_ascii=False,
                    indent=2,
                )

        return metrics
    
    def run_coverage_experiment(
        self,
        num_layers: int = 16,
        d_model: int = 128,
        coverages: list = None,
        epochs: int = 300,
        batch_size: int = 32,
        lr: float = 1e-4,
        generation_log_every: int = 20,
    ):
        """实验科目 1：确定覆盖短板"""
        if coverages is None:
            coverages = [0.2, 0.4, 0.6, 0.8, 1.0]
        
        results = {}
        n_Y = 12
        
        for cov in coverages:
            print(f"\n{'='*60}")
            print(f"覆盖率实验：{cov*100:.0f}%")
            print(f"{'='*60}\n")
            result_key = f"coverage_{int(cov*100)}"
            results[result_key] = self._run_single_setting(
                experiment_type="coverage",
                result_key=result_key,
                tracked_value=cov,
                tracked_name="coverage",
                num_layers=num_layers,
                d_model=d_model,
                coverage=cov,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                n_Y=n_Y,
                generation_log_every=generation_log_every,
            )
        
        # 保存汇总结果
        summary_path = self.output_dir / "coverage_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        
        self._plot_coverage_curve(results)
        self._log_summary_to_wandb(results, "coverage")
        
        return results
    
    def run_depth_experiment(
        self,
        coverage: float = 1.0,
        d_model: int = 128,
        depths: list = None,
        epochs: int = 300,
        batch_size: int = 32,
        lr: float = 1e-4,
        generation_log_every: int = 20,
    ):
        """实验科目 2：确定深度短板"""
        if depths is None:
            depths = [1, 2, 4, 8, 16]
        
        results = {}
        n_Y = 12
        
        for depth in depths:
            print(f"\n{'='*60}")
            print(f"深度实验：{depth}层")
            print(f"{'='*60}\n")
            result_key = f"depth_{depth}"
            results[result_key] = self._run_single_setting(
                experiment_type="depth",
                result_key=result_key,
                tracked_value=depth,
                tracked_name="num_layers",
                num_layers=depth,
                d_model=d_model,
                coverage=coverage,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                n_Y=n_Y,
                generation_log_every=generation_log_every,
            )
        
        summary_path = self.output_dir / "depth_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        
        self._plot_depth_curve(results)
        self._log_summary_to_wandb(results, "depth")
        
        return results
    
    def run_capacity_experiment(
        self,
        coverage: float = 1.0,
        num_layers: int = 16,
        capacities: list = None,
        epochs: int = 300,
        batch_size: int = 32,
        lr: float = 1e-4,
        generation_log_every: int = 20,
    ):
        """实验科目 3：确定容量短板"""
        if capacities is None:
            capacities = [8, 16, 32, 64, 128]
        
        results = {}
        n_Y = 12
        
        for d_model in capacities:
            print(f"\n{'='*60}")
            print(f"容量实验：隐藏维度={d_model}")
            print(f"{'='*60}\n")
            result_key = f"capacity_{d_model}"
            results[result_key] = self._run_single_setting(
                experiment_type="capacity",
                result_key=result_key,
                tracked_value=d_model,
                tracked_name="d_model",
                num_layers=num_layers,
                d_model=d_model,
                coverage=coverage,
                epochs=epochs,
                batch_size=batch_size,
                lr=lr,
                n_Y=n_Y,
                generation_log_every=generation_log_every,
            )
        
        summary_path = self.output_dir / "capacity_summary.json"
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(results, f, indent=2)
        
        self._plot_capacity_curve(results)
        self._log_summary_to_wandb(results, "capacity")
        
        return results

    def _run_single_setting(
        self,
        experiment_type: str,
        result_key: str,
        tracked_value,
        tracked_name: str,
        num_layers: int,
        d_model: int,
        coverage: float,
        epochs: int,
        batch_size: int,
        lr: float,
        n_Y: int,
        generation_log_every: int,
    ) -> dict:
        config = {
            "experiment_type": experiment_type,
            "coverage": coverage,
            "num_layers": num_layers,
            "d_model": d_model,
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": lr,
            "n_Y": n_Y,
            "generation_log_every": generation_log_every,
        }

        ts = datetime.now().strftime('%Y%m%d_%H%M%S')
        cov_str = f"{coverage:.2f}".rstrip('0').rstrip('.')
        lr_str = f"{lr:.0e}" if lr < 0.001 else f"{lr:g}"
        run_name = f"{experiment_type}|{result_key}|L{num_layers}|D{d_model}|cov{cov_str}|lr{lr_str}|bs{batch_size}|{ts}"
        wandb_meta = self.init_wandb(
            experiment_type,
            config,
            run_name=run_name,
            tags=[result_key, f"L{num_layers}", f"D{d_model}", f"cov{cov_str}", f"lr{lr_str}", f"bs{batch_size}"]
        )

        train_loader, test_loader, tokenizer = create_dataloaders(
            self.train_path,
            self.test_path,
            batch_size=batch_size,
            coverage=coverage,
            max_seq_len=2000
        )

        vocab_size = len(tokenizer)
        model = create_model(
            vocab_size=vocab_size,
            num_layers=num_layers,
            d_model=d_model,
            pad_token_id=tokenizer['<pad>']
        ).to(self.device)
        optimizer = optim.Adam(model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss(ignore_index=-100)

        wandb.watch(model, log="all", log_freq=10)

        train_token_accs = []
        val_token_accs = []
        train_losses = []
        val_losses = []
        generation_sample_accs = []
        generation_chain_accs = []
        generation_epochs = []

        for epoch in range(1, epochs + 1):
            train_loader.dataset.reshuffle()

            train_token_acc, train_loss = self.train_epoch(
                model, train_loader, optimizer, criterion
            )
            val_token_acc, val_loss = self.evaluate_teacher_forced(
                model, test_loader, criterion
            )

            train_token_accs.append(train_token_acc)
            val_token_accs.append(val_token_acc)
            train_losses.append(train_loss)
            val_losses.append(val_loss)

            log_payload = {
                "epoch": epoch,
                "train_token_accuracy": train_token_acc,
                "val_token_accuracy": val_token_acc,
                "train_loss": train_loss,
                "val_loss": val_loss,
                tracked_name: tracked_value,
            }

            if epoch % generation_log_every == 0 or epoch == epochs:
                generation_path = (
                    self.output_dir / "generation_logs" / f"{result_key}_epoch_{epoch:03d}.json"
                )
                generation_metrics = self.evaluate_generation(
                    model,
                    test_loader,
                    tokenizer,
                    save_path=generation_path
                )
                generation_sample_accs.append(generation_metrics["sample_accuracy"])
                generation_chain_accs.append(generation_metrics["chain_accuracy"])
                generation_epochs.append(epoch)
                log_payload.update({
                    "generation_sample_accuracy": generation_metrics["sample_accuracy"],
                    "generation_chain_accuracy": generation_metrics["chain_accuracy"],
                })

            wandb.log(log_payload)

            if epoch % 20 == 0 or epoch == 1:
                message = (
                    f"Epoch {epoch:3d} | Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
                    f"Train Token Acc: {train_token_acc:.4f} | Val Token Acc: {val_token_acc:.4f}"
                )
                if generation_epochs and generation_epochs[-1] == epoch:
                    message += (
                        f" | Gen Chain Acc: {generation_chain_accs[-1]:.4f}"
                        f" | Gen Sample Acc: {generation_sample_accs[-1]:.4f}"
                    )
                print(message)

        if len(train_token_accs) >= 10:
            last_10_accs = train_token_accs[-10:]
        else:
            last_10_accs = train_token_accs

        avg_acc = float(np.mean(last_10_accs))
        b_key = {
            "coverage": "B_cov",
            "depth": "B_dep",
            "capacity": "B_cap",
        }[experiment_type]
        b_value = float(avg_acc * 5000)

        result = {
            tracked_name if experiment_type != "depth" else "depth": tracked_value,
            "wandb_run_id": wandb_meta["run_id"],
            "wandb_run_name": wandb_meta["run_name"],
            "train_token_accs": train_token_accs,
            "val_token_accs": val_token_accs,
            "train_losses": train_losses,
            "val_losses": val_losses,
            "generation_sample_accs": generation_sample_accs,
            "generation_chain_accs": generation_chain_accs,
            "generation_epochs": generation_epochs,
            b_key: b_value,
            "avg_train_token_acc_last_10": avg_acc,
        }

        wandb.log({
            b_key: b_value,
            "avg_train_token_acc_last_10": avg_acc,
            "final_train_token_accuracy": train_token_accs[-1],
            "final_val_token_accuracy": val_token_accs[-1],
            "final_generation_sample_accuracy": generation_sample_accs[-1] if generation_sample_accs else 0.0,
            "final_generation_chain_accuracy": generation_chain_accs[-1] if generation_chain_accs else 0.0,
        })

        save_path = self.output_dir / f"{result_key}.json"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with open(save_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2)

        wandb.finish()
        return result
    
    def _plot_coverage_curve(self, results: dict):
        """绘制覆盖率实验曲线"""
        plt.figure(figsize=(12, 8))
        
        for key, data in results.items():
            cov = data['coverage'] * 100
            plt.plot(data['train_token_accs'], label=f'Train Token {cov:.0f}%', alpha=0.7)
            plt.plot(data['val_token_accs'], label=f'Val Token {cov:.0f}%', linestyle='--', alpha=0.7)
        
        plt.xlabel('Epoch')
        plt.ylabel('Token Accuracy')
        plt.title('Coverage Bottleneck Experiment (Token Accuracy)')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        save_path = self.output_dir.parent / "plots" / "coverage_curve.png"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"曲线图保存至：{save_path}")
    
    def _plot_depth_curve(self, results: dict):
        """绘制深度实验曲线"""
        plt.figure(figsize=(12, 8))
        
        for key, data in results.items():
            depth = data['depth']
            plt.plot(data['train_token_accs'], label=f'Train Token L={depth}', alpha=0.7)
            plt.plot(data['val_token_accs'], label=f'Val Token L={depth}', linestyle='--', alpha=0.7)
        
        plt.xlabel('Epoch')
        plt.ylabel('Token Accuracy')
        plt.title('Depth Bottleneck Experiment (Token Accuracy)')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        save_path = self.output_dir.parent / "plots" / "depth_curve.png"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"曲线图保存至：{save_path}")
    
    def _plot_capacity_curve(self, results: dict):
        """绘制容量实验曲线"""
        plt.figure(figsize=(12, 8))
        
        for key, data in results.items():
            d_model = data['d_model']
            plt.plot(data['train_token_accs'], label=f'Train Token D={d_model}', alpha=0.7)
            plt.plot(data['val_token_accs'], label=f'Val Token D={d_model}', linestyle='--', alpha=0.7)
        
        plt.xlabel('Epoch')
        plt.ylabel('Token Accuracy')
        plt.title('Capacity Bottleneck Experiment (Token Accuracy)')
        plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        
        save_path = self.output_dir.parent / "plots" / "capacity_curve.png"
        save_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=300)
        plt.close()
        print(f"曲线图保存至：{save_path}")
    
    def _log_summary_to_wandb(self, results: dict, experiment_type: str):
        """将汇总结果记录到 WandB"""
        summary_data = []
        for key, data in results.items():
            if experiment_type == "coverage":
                summary_data.append({
                    "Coverage": f"{data['coverage']*100:.0f}%",
                    "B_coefficient": data.get('B_cov', 0),
                    "Final Train Token Acc": data['train_token_accs'][-1],
                    "Final Val Token Acc": data['val_token_accs'][-1],
                    "Final Gen Chain Acc": data['generation_chain_accs'][-1] if data['generation_chain_accs'] else 0.0,
                    "Final Gen Sample Acc": data['generation_sample_accs'][-1] if data['generation_sample_accs'] else 0.0,
                    "Avg Train Token Acc (last 10)": data['avg_train_token_acc_last_10']
                })
            elif experiment_type == "depth":
                summary_data.append({
                    "Depth (Layers)": data['depth'],
                    "B_coefficient": data.get('B_dep', 0),
                    "Final Train Token Acc": data['train_token_accs'][-1],
                    "Final Val Token Acc": data['val_token_accs'][-1],
                    "Final Gen Chain Acc": data['generation_chain_accs'][-1] if data['generation_chain_accs'] else 0.0,
                    "Final Gen Sample Acc": data['generation_sample_accs'][-1] if data['generation_sample_accs'] else 0.0,
                    "Avg Train Token Acc (last 10)": data['avg_train_token_acc_last_10']
                })
            elif experiment_type == "capacity":
                summary_data.append({
                    "Capacity (d_model)": data['d_model'],
                    "B_coefficient": data.get('B_cap', 0),
                    "Final Train Token Acc": data['train_token_accs'][-1],
                    "Final Val Token Acc": data['val_token_accs'][-1],
                    "Final Gen Chain Acc": data['generation_chain_accs'][-1] if data['generation_chain_accs'] else 0.0,
                    "Final Gen Sample Acc": data['generation_sample_accs'][-1] if data['generation_sample_accs'] else 0.0,
                    "Avg Train Token Acc (last 10)": data['avg_train_token_acc_last_10']
                })
        
        wandb.init(project=self.wandb_project, mode=self.wandb_mode, reinit=True)
        wandb.log({
            f"{experiment_type}_summary_table": wandb.Table(dataframe=pd.DataFrame(summary_data))
        })
        
        plot_path = self.output_dir.parent / "plots" / f"{experiment_type}_curve.png"
        if plot_path.exists():
            wandb.log({
                f"{experiment_type}_curve": wandb.Image(str(plot_path))
            })
        
        wandb.finish()


def main():
    parser = argparse.ArgumentParser(description='单轴校准实验（修复版）')
    parser.add_argument('--experiment', type=str, default='all',
                       choices=['coverage', 'depth', 'capacity', 'all'],
                       help='实验类型')
    parser.add_argument('--train_path', type=str, 
                       default='./data/chain_reasoning/train_d4_nY12.json')
    parser.add_argument('--test_path', type=str,
                       default='./data/chain_reasoning/test_d4_nY12.json')
    parser.add_argument('--output_dir', type=str,
                       default='./results/single_axis')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--wandb_project', type=str, 
                       default='Coverage–Depth–Capacity bottleneck-v6.0')
    parser.add_argument('--wandb_mode', type=str, default='offline',
                       choices=['online', 'offline', 'disabled'],
                       help='WandB 运行模式')
    parser.add_argument('--generation_log_every', type=int, default=20,
                       help='每隔多少个 epoch 记录一次逐样本生成结果')
    
    args = parser.parse_args()
    
    experiment = SingleAxisExperiment(
        train_path=args.train_path,
        test_path=args.test_path,
        output_dir=args.output_dir,
        device=args.device,
        wandb_project=args.wandb_project,
        wandb_mode=args.wandb_mode,
    )
    
    if args.experiment in ['coverage', 'all']:
        coverage_dir = Path(args.output_dir) / 'coverage'
        experiment.output_dir = coverage_dir
        experiment.run_coverage_experiment(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            generation_log_every=args.generation_log_every,
        )
    
    if args.experiment in ['depth', 'all']:
        depth_dir = Path(args.output_dir) / 'depth'
        experiment.output_dir = depth_dir
        experiment.run_depth_experiment(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            generation_log_every=args.generation_log_every,
        )
    
    if args.experiment in ['capacity', 'all']:
        capacity_dir = Path(args.output_dir) / 'capacity'
        experiment.output_dir = capacity_dir
        experiment.run_capacity_experiment(
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            generation_log_every=args.generation_log_every,
        )
    
    print("\n" + "="*60)
    print("所有实验完成！")
    print(f"WandB Project: {args.wandb_project}")
    print("="*60)


if __name__ == '__main__':
    main()