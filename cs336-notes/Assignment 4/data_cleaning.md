### 数据清洗
数据清洗包括：
- 数据过滤算法：如分类器
- 数据过滤应用：如语言、质量、毒性过滤
- 数据去除算法：如布隆过滤器、MinHash, LSH

### 数据过滤算法
通用策略，给定目标数据集 T 和原始数据集 R，找到 R 中与 T 相似的子集：
- 基于 R 和 T 估计模型并导出评分函数
- 根据得分保留 R 中的样本

KenLM（T 的生成模型）：
- score(x) = p_T(x)
- 随机保留得分大于等于阈值的样本 x

fastText（判别分类器）：
- score(x) = p(T|x)
- 随机保留得分大于等于阈值的样本 x

DSIR（重要性重采样）：
- score(x) = p_T(x) / p_R(x)
- 以与得分成正比的概率对样本 x 进行重采样

#### KenLM
KenLM是一个使用Kneser-Ney平滑的n-gram模型：
- 最初用于机器翻译的快速实现
- 用于数据过滤的常用语言模型
- 极其简单/快速：只需计数和归一化

n-gram 语言模型的最大似然估计：
- n = 3：p(in | the cat) = count(the cat in) / count(the cat)
- 问题：计数稀疏（对于较大的 n，许多 n-gram 的计数为 0）
- 解决方案：使用 Kneser-Ney 平滑来处理未见过的 n-gram


```python
from dataclasses import dataclass
import math
import torch
import torch.nn as nn
from torch.nn.functional import softmax
import numpy as np
import kenlm
import fasttext
import itertools
import mmh3
from bitarray import bitarray
from basic_util import count, repeat
from file_util import download_file
```


```python
# Download a KenLM language model
model_url = "https://hf-mirror.com/edugp/kenlm/resolve/main/wikipedia/en.arpa.bin"
model_path = "./var/en.arpa.bin"
download_file(model_url, model_path)
model = kenlm.Model(model_path)
# Use the language model
def compute(content: str):
    # Hacky preprocessing
    content = "<s> " + content.replace(",", " ,").replace(".", " .") + " </s>"
    # log p(content)
    score = model.score(content)
    # Perplexity normalizes by number of tokens to avoid favoring short documents
    num_tokens = len(list(model.full_scores(content)))
    perplexity = math.exp(-score / num_tokens)
    return score, perplexity
score, perplexity = compute("Stanford University was founded in 1885 by Leland and Jane Stanford as a tribute to the memory of their only child, Leland Stanford Jr.")  
score, perplexity = compute("If you believe that the course staff made an objective error in grading, you may submit a regrade request on Gradescope within 3 days after the grades are released.")  
score, perplexity = compute("asdf asdf asdf asdf asdf")  
score, perplexity = compute("the the the the the the the the the the the the the the the the")  
```


#### fastText 分类器
fastText 用于文本分类（如，情感分类），它是一个快速的文本分类器，性能与速度慢得多的神经网络分类器一样好


```python
# 基础词袋模型（Embedding模型）
L = 32                              # Length of input
V = 8192                            # Vocabulary size
K = 64                              # Number of classes
W = nn.Embedding(V, K)              # Embedding parameters (V x K)
x = torch.randint(V, (L,))          # Input tokens (L) - e.g., ["the", "cat", "in", "the", "hat"]
y = softmax(W(x).mean(dim=0))       # Output probabilities (K)
y.shape
```

    /tmp/ipykernel_50092/1279801038.py:7: UserWarning: Implicit dimension choice for softmax has been deprecated. Change the call to include dim=X as an argument.
      y = softmax(W(x).mean(dim=0))       # Output probabilities (K)





    torch.Size([64])




```python
# fastText 分类器
H = 16                              # Hidden dimension
W = nn.Embedding(V, H)              # Embedding parameters (V x H)
U = nn.Linear(H, K)                 # Head parameters (H x K)
y = softmax(U(W(x).mean(dim=0)))    # Output probabilities (K)
y.shape
```

    /tmp/ipykernel_50092/2931872219.py:5: UserWarning: Implicit dimension choice for softmax has been deprecated. Change the call to include dim=X as an argument.
      y = softmax(U(W(x).mean(dim=0)))    # Output probabilities (K)





    torch.Size([64])




```python
# n-grams 词袋模型
x = ["the cat", "cat in", "in the", "the hat"]
num_bins = 8
hashed_x = [hash(bigram) % num_bins for bigram in x]
hashed_x
```




    [2, 5, 1, 5]



#### DSIR
基于重要性重采样（DSIR）的语言模型数据选择

设置：
- 目标数据集 $D_p$（小）
- 候选（原始）数据集 $D_q$（大）

方法一：
- 将目标分布 p 拟合到 $D_p$
- 将候选分布 q 拟合到 $D_q$
- 使用 p、q 和原始样本 $D_q$ 进行重要性重采样

问题：目标数据 D_p 太小，无法估计出好的模型

方法二：
- 使用哈希 n-gram


```python
training_text = "the cat in the hat"
# Hash the n-grams
num_bins = 4
def get_hashed_ngrams(text: str):
    ngrams = text.split(" ")  # Unigram for now
    return [hash(ngram) % num_bins for ngram in ngrams]
training_hashed_ngrams = get_hashed_ngrams(training_text)  # @inspect training_hashed_ngrams
# Learn unigram model
probs = [count(training_hashed_ngrams, x) / len(training_hashed_ngrams) for x in range(num_bins)]  # @inspect probs
# Evaluate probability of any sentence
hashed_ngrams = get_hashed_ngrams("the text")  # @inspect hashed_ngrams
prob = np.prod([probs[x] for x in hashed_ngrams])  # @inspect prob

prob
```




    np.float64(0.16000000000000003)




```python
## 重要性采样
vocabulary = [0, 1, 2, 3]
p = [0.1, 0.2, 0.3, 0.4]
q = [0.4, 0.3, 0.2, 0.1]
# 1. Sample from q
n = 100
samples = np.random.choice(vocabulary, p=q, size = n)  # @inspect samples
# 2. Compute weights over samples (w \propto p/q)
w = [p[x] / q[x] for x in samples]  # @inspect w
z = sum(w)  # @inspect z
w = [w_i / z for w_i in w]  # @inspect w
# 3. Resample
samples = np.random.choice(samples, p=w, size=n)  # @inspect samples
```

### 数据过滤应用
语言识别：

质量过滤：

毒性过滤：

#### 语言识别
查找特定语言（例如英语）的文本

为什么不直接采用多语言呢？
- 数据：难以对任何给定语言的高质量数据进行整理/处理
- 计算：在计算资源受限的情况下，分配给任何给定语言的计算资源/词元数量较少

使用fasttext存在的问题：
- 难以处理短序列
- 难以处理资源匮乏的语言
- 可能意外过滤掉英语方言
- 难以处理相似语言（例如马来语和印尼语）
- 对语码转换（例如西班牙语+英语）的定义不明确


```python
# Download the model
model_url = "https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.bin"
model_path = "./var/lid.176.bin"
download_file(model_url, model_path)
model = fasttext.load_model(model_path)
# Make predictions
predictions = model.predict(["The quick brown fox jumps over the lazy dog."])  # English @inspect predictions
predictions = model.predict(["The quick brown fox jumps over the lazy dog. The quick brown fox jumps over the lazy dog."])  # Duplicate @inspect predictions
predictions = model.predict(["OMG that movie was 🔥🔥! So dope 😎🤘!"])  # Informal English @inspect predictions
predictions = model.predict(["Auf dem Wasser zu singen"])  # German @inspect predictions
predictions = model.predict(["The quadratic formula is xxx."])  # Latex @inspect predictions
predictions = model.predict(["for (int i = 0; i < 10; i++)"])  # C++ @inspect predictions
predictions = model.predict(["Hello!"])  # English @inspect predictions
predictions = model.predict(["Bonjour!"])  # French @inspect predictions
predictions = model.predict(["Feliz Navidad / Próspero año y felicidad / I wanna wish you a Merry Christmas"])  # Spanish + English @inspect predictions
predictions
```

    Warning : `load_model` does not return WordVectorModel or SupervisedModel any more, but a `FastText` object which is very similar.





    ([['__label__es']], [array([0.935495], dtype=float32)])



#### 质量过滤
基于模型的过滤（例如 GPT-3、LLaMA、DCLM）

例如GPT3，基于词特征训练线性分类器，根据得分随机保留文档

#### 毒性过滤
数据集：Jigsaw 毒性评论数据集 (2018)

项目目标：帮助人们进行更健康的在线讨论


```python
@dataclass
class Example:
    text: str
    label: int
# Examples from the dataset: (obscene, text)
train_examples = [
    Example(label=0, text="Are you threatening me for disputing neutrality? I know in your country it's quite common to bully your way through a discussion and push outcomes you want. But this is not Russia."),
    Example(label=1, text="Stupid peace of shit stop deleting my stuff asshole go die and fall in a hole go to hell!"),
]
# Download model
model_url = "https://dolma-artifacts.org/fasttext_models/jigsaw_fasttext_bigrams_20230515/jigsaw_fasttext_bigrams_nsfw_final.bin"
model_path = "./var/jigsaw_fasttext_bigrams_nsfw_final.bin"
download_file(model_url, model_path)
model = fasttext.load_model(model_path)
# Make predictions
predictions = model.predict([train_examples[0].text])  # @inspect predictions
predictions = model.predict([train_examples[1].text])  # @inspect predictions
predictions = model.predict(["I love strawberries"])  # @inspect predictions
print(f"I love strawberries---score:{predictions}")
predictions = model.predict(["I hate strawberries"])  # @inspect predictions
print(f"I hate strawberries---score:{predictions}")
```

    I love strawberries---score:([['__label__non-nsfw']], [array([1.00001], dtype=float32)])
    I hate strawberries---score:([['__label__non-nsfw']], [array([1.00001], dtype=float32)])


    Warning : `load_model` does not return WordVectorModel or SupervisedModel any more, but a `FastText` object which is very similar.


### 数据去重
重复内容的类型：
- 完全重复（镜像站点、GitHub 分支）
- 近似重复：文本内容相同，但仅有少量词元差异

去重的优点：
- 去重训练数据能够提升语言模型的性能 [Lee+ 2021]
- 训练效率更高（因为词元更少）
- 避免死记硬背（可以降低版权和隐私风险）关注点）

#### Hash
哈希函数 h 将元素映射到哈希值，效率高但是容易碰撞

改进：
- 加密哈希函数（SHA-256）：抗碰撞，速度慢（用于比特币）
- DJB2、MurmurHash、CityHash：不抗碰撞，速度快（用于哈希表）


```python
h = mmh3.hash("hello")
h
```




    613153351



#### 精确去除
使用精确匹配匹配重复字符串的方式去重，删除除一个以外的所有匹配项

优点：
- 简单、语义清晰、高精度

缺点：
- 不会对近似重复项进行去重
- 从文档中间删除一个包含重复句子的片段后，生成的文档可能不再连贯


```python
# Original items
items = ["Hello!", "hello", "hello there", "hello", "hi", "bye"]  # @inspect items
# Compute hash -> list of items with that hash
hash_items = itertools.groupby(sorted(items, key=mmh3.hash), key=mmh3.hash)
# Keep one item from each group
deduped_items = [next(group) for h, group in hash_items]  # @inspect deduped_items

deduped_items
```




    ['hi', 'bye', 'hello', 'hello there', 'Hello!']



#### 布隆过滤器
用于测试集合元素的高效近似数据结构

布隆过滤器的特性：
- 内存效率高
- 可以更新，但不能删除
- 如果返回False，则肯定为False
- 如果返回True，则很可能为True，但也有很小的概率为False
- 可以通过增加时间/计算量，将误报率呈指数级下降


```python
def build_table(items: list[str], num_bins: int):
    """Build a Bloom filter table of size `num_bins`, inserting `items` into it."""
    table = bitarray(num_bins)  # @inspect table
    for item in items:
        h = mmh3.hash(item) % num_bins  # @inspect item, @inspect h
        table[h] = 1  # @inspect table
    return table
def build_table_k(items: list[str], num_bins: int, k: int):
    """Build a Bloom filter table of size `num_bins`, inserting `items` into it.
    Use `k` hash functions."""
    table = bitarray(num_bins)  # @inspect table
    for item in items:
        # For each of the k functions
        for seed in range(k):
            h = mmh3.hash(item, seed) % num_bins  # @inspect item, @inspect h, @inspect seed
            table[h] = 1  # @inspect table
    return table
def query_table(table: bitarray, item: str, num_bins: int, seed: int = 0):
    """Return whether `item` is in the `table`."""
    h = mmh3.hash(item, seed) % num_bins
    return table[h]
def query_table_k(table: bitarray, item: str, num_bins: int, k: int):
    """Return 1 if table set to 1 for all `k` hash functions."""
    return int(all(
        query_table(table, item, num_bins, seed)
        for seed in range(k)
    ))

items = ["the", "cat", "in", "the", "hat"]
non_items = ["what", "who", "why", "when", "where", "which", "how"]
# First, make the range of hash function small (small number of bins).
m = 16  # Number of bins
table = build_table(items, m)
for item in items:
    assert query_table(table, item, m) == 1
result = {item: query_table(table, item, m) for item in non_items}  # @inspect result
num_mistakes = count(result.values(), True)  # @inspect num_mistakes
false_positive_rate = num_mistakes / (len(items) + num_mistakes)  # @inspect false_positive_rate

# Problem: false positives for small bins
# Naive solution: increase the number of bins
# Error probability is O(1/num_bins), decreases polynomially with memory
# Better solution: use more hash functions

k = 2  # Number of hash functions
table = build_table_k(items, m, k)
for item in items:
    assert query_table_k(table, item, m, k) == 1
result = {item: query_table_k(table, item, m, k) for item in non_items}  # @inspect result
num_mistakes = count(result.values(), 1)  # @inspect num_mistakes
false_positive_rate = num_mistakes / (len(items) + num_mistakes)  # @inspect false_positive_rate
print(f"false_positive_rate:{false_positive_rate}")
```

    false_positive_rate:0.16666666666666666


#### MinHash

相似度度量方式： Jaccard 相似度
- 定义：Jaccard(A, B) = |A ∩ B| / |A ∪ B|

如果两个文档的 Jaccard 相似度 >= 阈值，则称它们为近似重复文档

算法挑战：在线性时间内找到近似重复文档

**MinHash：一个随机哈希函数 h，使得 Pr[h(A) = h(B)] = Jaccard(A, B)**


```python
def compute_jaccard(A, B):
        intersection = len(A & B)  # @inspect intersection
        union = len(A | B)  # @inspect union
        return intersection / union

def minhash(S: set[str], seed: int):
    return min(mmh3.hash(x, seed) for x in S)

A = {"1", "2", "3", "4"}
B = {"1", "2", "3", "5"}
jaccard = compute_jaccard(A, B)  # @inspect jaccard

# Verify MinHash approximates Jaccard as advertised
n = 100  # Generate this many random hash functions
matches = [minhash(A, seed) == minhash(B, seed) for seed in range(n)]
estimated_jaccard = count(matches, True) / len(matches)  # @inspect estimated_jaccard
assert abs(estimated_jaccard - jaccard) < 0.01
```

#### 局部敏感哈希 (LSH)
假设我们只使用一个 MinHash 函数对两个集合A、B进行哈希处理：P[A 和 B 发生冲突] = Jaccard(A, B)

相似度越高的项发生冲突的可能性越大，但随机性非常强。
所以我们需要以某种方式提高碰撞的概率Jaccard(A, B)，这样更容易发现相似性高的内容

具体而言：
- 使用 n 个哈希函数
- 将其分成 b 个带，每个带包含 r 个哈希函数(n = b * r)
- 如果对于某个频带，其所有哈希函数返回相同的值，则称 A 和 B 发生碰撞。

带的个数越多，会提高碰撞概率；而带中哈希函数越多，则会减少碰撞概率


```python
n = 12      # Number of hash functions
b = 3       # Number of bands
r = 4       # Number of hash functions per band

def get_prob_collision(sim, b, r):  # @inspect sim, @inspect b, @inspect r
    prob_match = sim ** r                        # Probability that a fixed band matches  @inspect prob_match
    prob_collision = 1 - (1 - prob_match) ** b   # Probability that some band matches  @inspect prob_collision
    return prob_collision

sims = [0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.98]
probs = {sim: get_prob_collision(sim=sim, b=10, r=10) for sim in sims}  # @inspect probs
print(f"b = 10, r = 10 probs:{probs}")
# Increasing r sharpens the threshold and moves the curve to the right (harder to match)
probs = {sim: get_prob_collision(sim=sim, b=10, r=20) for sim in sims}  # @inspect probs
print(f"b = 10, r = 20 probs:{probs}")
# Increasing b moves the curve to the left (easier to match)
probs = {sim: get_prob_collision(sim=sim, b=20, r=20) for sim in sims}  # @inspect probs
print(f"b = 20, r = 20 probs:{probs}")
```

    b = 10, r = 10 probs:{0.7: 0.24914417423121082, 0.75: 0.4398848046250401, 0.8: 0.6788599735928997, 0.85: 0.8883561842922729, 0.9: 0.9862610183556292, 0.95: 0.999891783915662, 0.98: 0.9999999580450986}
    b = 10, r = 20 probs:{0.7: 0.007950636881415285, 0.75: 0.03126337888689601, 0.8: 0.10949086440906874, 0.85: 0.3265265704029475, 0.9: 0.7264487568116678, 0.95: 0.9881951109097257, 0.98: 0.9999835371130633}
    b = 20, r = 20 probs:{0.7: 0.015838061136010495, 0.75: 0.061549358914366414, 0.8: 0.2069934794290924, 0.85: 0.546433539626784, 0.9: 0.9251697173501179, 0.95: 0.9998606445935663, 0.98: 0.9999999997289734}



```python

```
