# CS336 Spring 2025 Assignment 5: Alignment

For a full description of the assignment, see the assignment handout at
[cs336_spring2025_assignment5_alignment.pdf](./cs336_spring2025_assignment5_alignment.pdf)

We include a supplemental (and completely optional) assignment on safety alignment, instruction tuning, and RLHF at [cs336_spring2025_assignment5_supplement_safety_rlhf.pdf](./cs336_spring2025_assignment5_supplement_safety_rlhf.pdf)


## Personal implementation
src
```sh
tests/adapters.py
```

train (eg. sft, ei, dpo, grpo)
```sh
train/*.py
```

evaluation (eg. math-500, mmlu, gsm8k)
```sh
evaluation/*.py
```

test all modules
```sh
uv run pytest
```

test specified module
```sh
uv run pytest tests/test_xxx.py
```

test specified functions
```sh
uv run pytest -k test_xxx
```

**Note:**  
An extra space on the last line of the prompt file in alpaca_sft.prompt caused the test_packed_sft_dataset test case to fail regardless.  
**Solution: Remove the last space.**
![Alt text](image.png)

## cs336 assigment 1-5 study notes

**All my study notes on CS336 are located in the cs336-notes directory.**
