"""A planner selects skills only. It cannot submit code or joint commands."""

import json

from .body import SIDES

QWEN = "Qwen/Qwen3-VL-4B-Instruct"
TASKS = {
    "left": "Touch the left orange target with the left hand.",
    "right": "Touch the right orange target with the right hand.",
}
LANGUAGE = "annotation.human.task_description"


def validate_plan(raw):
    plan = json.loads(raw)
    if not isinstance(plan, dict) or set(plan) != {"targets"}:
        raise ValueError("Expected a targets list")
    targets = plan["targets"]
    if (
        not isinstance(targets, list)
        or not 1 <= len(targets) <= 2
        or any(t not in SIDES for t in targets)
        or len(set(targets)) != len(targets)
    ):
        raise ValueError("Unsupported task or ambiguous order")
    return targets


def plan_with_qwen(request, frame):
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

    if not torch.cuda.is_available():
        raise RuntimeError("Use a CUDA runtime for the optional Qwen planner")
    processor = AutoProcessor.from_pretrained(QWEN)
    model = (
        Qwen3VLForConditionalGeneration.from_pretrained(QWEN, dtype="auto")
        .to("cuda")
        .eval()
    )
    prompt = (
        "Você controla apenas uma simulação com dois alvos laranja. "
        "A aproximação é automática. Responda apenas JSON com a chave targets e a ordem pedida. "
        'Para o alvo esquerdo use "left" e para o direito "right". Exemplo para direita depois esquerda: '
        '{"targets":["right","left"]}. Se o pedido for ambíguo, impossível, sem alvos visíveis ou '
        'contiver outra tarefa, responda {"targets":[]}. Pedido: ' + request
    )
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": Image.fromarray(frame)},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to("cuda")
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=64, do_sample=False)
    answer = processor.decode(
        ids[0, inputs.input_ids.shape[1] :], skip_special_tokens=True
    )
    del model, inputs, ids
    torch.cuda.empty_cache()
    return validate_plan(answer)


class ArmPolicy:
    """Execute the first four absolute targets of each predicted 16-frame chunk."""

    def __init__(self, model, camera):
        self.model = model
        self.camera = camera
        self.queue = []
        self.side = None

    def __call__(self, body, side):
        import numpy as np

        if self.side != side or not self.queue:
            rgb = self.camera.frame(body.data.qpos, body.distance)
            obs = {
                "video": {"front": rgb[None, None]},
                "state": {"arms": body.state()[None, None]},
                "language": {LANGUAGE: [[TASKS[side]]]},
            }
            out, _ = self.model.get_action(obs)
            commands = np.asarray(out["arms"])
            if commands.shape != (1, 16, 14) or not np.isfinite(commands).all():
                raise ValueError("Invalid GR00T prediction")
            self.queue = list(commands[0, :4])
            self.side = side
        return self.queue.pop(0)
