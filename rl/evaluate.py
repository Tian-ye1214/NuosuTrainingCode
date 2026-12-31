"""One greedy completion per text or image in the SFT test set."""

from itertools import zip_longest
from math import exp

from tqdm import tqdm

from qwen_lora.datasets import load_alpaca, make_messages
from qwen_lora.metrics import generation_scores
from .console import write_dialogue
from .rewards import decode_completions


def evaluate_checkpoint(trainer):
    backend = trainer.backend
    config = backend.config
    records = load_alpaca(config['evaluation']['test_file'])
    batch_size = config['rollout']['max_num_seqs'] * backend.data_parallel_size
    limit = trainer.max_completion_length
    tokenizer = trainer._tokenizer
    generated, logprobs = [], []

    def prediction(row, output):
        choice = output.outputs[0]
        return list(choice.token_ids), choice.cumulative_logprob

    with tqdm(total=len(records), desc=f'Evaluation step {trainer.state.global_step}',
              unit='题', disable=not trainer.is_world_process_zero()) as progress, backend.generation_phase() as engine:
        for start in range(0, len(records), batch_size):
            batch = [dict(prompt=make_messages(row, trainer.system_prompt), images=row['images'])
                     for row in records[start:start + batch_size]]
            outputs = backend.generate_rows(engine, batch, prediction, n=1, seed=trainer.args.seed,
                                            max_tokens=limit, testing=True)
            if trainer.is_world_process_zero():
                if start == 0:
                    reply = decode_completions(tokenizer, [outputs[0][0]], trainer.eos_token_ids)[0]
                    write_dialogue(batch[0]['prompt'], reply)
                for tokens, logprob in outputs:
                    generated.append(tokens)
                    logprobs.append(logprob)
                progress.update(len(outputs))

    def metrics():
        references = tokenizer([row['output'] for row in records], add_special_tokens=False)['input_ids']
        scores = generation_scores(generated, references, tokenizer, [row['instruction'] for row in records], limit)
        scores['test/samples'] = len(generated)
        special = set(tokenizer.all_special_ids)
        tokens = matches = compared = 0
        nll = 0.0
        for prediction, reference, logprob in zip(generated, references, logprobs):
            if len(prediction) >= limit:
                continue
            tokens += len(prediction)
            nll -= logprob
            for actual, expected in zip_longest((t for t in prediction if t not in special), reference):
                matches += actual == expected
                compared += 1
        if tokens:
            loss = nll / tokens
            scores.update({'test/loss': loss, 'test/PPL': exp(loss)})
        if compared:
            scores['test/token_acc'] = matches / compared
        return scores

    return backend.main_call(metrics)
