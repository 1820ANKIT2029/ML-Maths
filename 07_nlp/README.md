# Module 07 · Natural Language Processing

**59 topics in 5 units** · Syllabus pp. 8–9 · [Revision guide and notation](REVISION.md)

[Independent problem · A causal model under intervention](../exercises/README.md#07-a-causal-model-under-intervention) · [Create a blank notebook](../tools/PRACTICE.md) · [Proof audit](../audit/07.md)

The recurring question in this module is what happens to meaning as text becomes a matrix. Begin with a pair of short sentences, follow their representations through a model and predict what information the model can recover. These original lessons follow a derivation-first approach inspired by [Stanford CS229](https://cs229.stanford.edu/syllabus-autumn2018.html). The [tagging lecture](lectures/04_pos_tagging.md) links to *Speech and Language Processing*. The [stopword lecture](lectures/02_stopwords.md) links to *Introduction to Information Retrieval*.

## A first study session

1. Start with [tokenization](notes/01_tokenization.md) and [one-hot encoding](notes/09_one_hot.md). Trace a word ID through a lookup table. Then compare [word counts](notes/10_bag_of_words.md) with [n-grams](notes/11_ngrams.md) on sentences with reversed word order.
2. Read [TF-IDF](lectures/12_tfidf.md) and [BM25](lectures/13_bm25.md). Predict which passage will rank higher when you repeat a term. Compare [dense retrieval](lectures/54_dense_retrieval.md) on a paraphrase.
3. Work through [Word2Vec](lectures/14_word2vec.md), [contextual embeddings](lectures/18_contextual_embeddings.md) and the [attention prerequisite](../06_deep_learning/notes/33_attention.md). Explain what changes for the word “bank” when its surrounding words change.
4. Compare [masked](notes/19_masked_lm.md) and [causal](notes/20_causal_lm.md) prediction. Then choose a path through training, retrieval, structured prediction or applications.

## How to work through a topic

- **Note** gives an intuition, a labeled flow diagram, equations with symbol meanings, a worked matrix example and a self-test. Pair the green row with the amber column to obtain the dark cell.
- **Lecture** develops the argument and adds a transfer problem with a worked solution. Try the question before reading the solution.
- **Notebook** contains a written problem, a hand calculation, a numerical check and a focused experiment. Predict the plot before reading the implementation. Finish with the transfer problem.

Open an individual notebook in Colab through **File → Upload notebook**. The notebooks are standalone and use NumPy, Matplotlib and, in selected examples, SciPy or scikit-learn. No credentials, downloads, GPU, audio generation or paid services are required. Experiments on larger systems isolate individual mechanisms using small arrays, local text or simulated responses. All notebooks are saved unexecuted.

## Further study

- [Hugging Face LLM Course](https://huggingface.co/learn/llm-course/chapter6/1) — Use Chapter 6 to compare how byte-pair encoding, WordPiece and Unigram split a word.
- [Natural Language Processing with Transformers](https://github.com/nlp-with-transformers/notebooks) — Trace a text classification example from tokens to class predictions in the Chapter 2 notebook.

## Syllabus checklist

### 1. Text preprocessing

- [x] a. Tokenization (Char, Word, BPE, WordPiece, SentencePiece) · [Note](notes/01_tokenization.md) · [Lecture](lectures/01_tokenization.md) · [Notebook](notebooks/01_tokenization.ipynb)
- [x] b. Stopword Removal · [Note](notes/02_stopwords.md) · [Lecture](lectures/02_stopwords.md) · [Notebook](notebooks/02_stopwords.ipynb)
- [x] c. Stemming & Lemmatization · [Note](notes/03_morphology.md) · [Lecture](lectures/03_morphology.md) · [Notebook](notebooks/03_morphology.ipynb)
- [x] d. POS Tagging · [Note](notes/04_pos_tagging.md) · [Lecture](lectures/04_pos_tagging.md) · [Notebook](notebooks/04_pos_tagging.ipynb)
- [x] e. NER · [Note](notes/05_ner.md) · [Lecture](lectures/05_ner.md) · [Notebook](notebooks/05_ner.ipynb)
- [x] f. Coreference Resolution · [Note](notes/06_coreference.md) · [Lecture](lectures/06_coreference.md) · [Notebook](notebooks/06_coreference.ipynb)
- [x] g. Dependency Parsing · [Note](notes/07_dependency_parsing.md) · [Lecture](lectures/07_dependency_parsing.md) · [Notebook](notebooks/07_dependency_parsing.ipynb)
- [x] h. Constituency Parsing · [Note](notes/08_constituency_parsing.md) · [Lecture](lectures/08_constituency_parsing.md) · [Notebook](notebooks/08_constituency_parsing.ipynb)

### 2. Text representation

- [x] a. One-Hot · [Note](notes/09_one_hot.md) · [Lecture](lectures/09_one_hot.md) · [Notebook](notebooks/09_one_hot.ipynb)
- [x] b. BoW · [Note](notes/10_bag_of_words.md) · [Lecture](lectures/10_bag_of_words.md) · [Notebook](notebooks/10_bag_of_words.ipynb)
- [x] c. N-grams · [Note](notes/11_ngrams.md) · [Lecture](lectures/11_ngrams.md) · [Notebook](notebooks/11_ngrams.ipynb)
- [x] d. TF-IDF · [Note](notes/12_tfidf.md) · [Lecture](lectures/12_tfidf.md) · [Notebook](notebooks/12_tfidf.ipynb)
- [x] e. BM25 · [Note](notes/13_bm25.md) · [Lecture](lectures/13_bm25.md) · [Notebook](notebooks/13_bm25.ipynb)
- [x] f. Word2Vec (Skip-gram, CBOW) · [Note](notes/14_word2vec.md) · [Lecture](lectures/14_word2vec.md) · [Notebook](notebooks/14_word2vec.ipynb)
- [x] g. GloVe · [Note](notes/15_glove.md) · [Lecture](lectures/15_glove.md) · [Notebook](notebooks/15_glove.ipynb)
- [x] h. FastText · [Note](notes/16_fasttext.md) · [Lecture](lectures/16_fasttext.md) · [Notebook](notebooks/16_fasttext.ipynb)
- [x] i. ELMo · [Note](notes/17_elmo.md) · [Lecture](lectures/17_elmo.md) · [Notebook](notebooks/17_elmo.ipynb)
- [x] j. Contextual Embeddings (BERT-based) · [Note](notes/18_contextual_embeddings.md) · [Lecture](lectures/18_contextual_embeddings.md) · [Notebook](notebooks/18_contextual_embeddings.ipynb)

### 3. Learning paradigms

- [x] a. MLM · [Note](notes/19_masked_lm.md) · [Lecture](lectures/19_masked_lm.md) · [Notebook](notebooks/19_masked_lm.ipynb)
- [x] b. CLM · [Note](notes/20_causal_lm.md) · [Lecture](lectures/20_causal_lm.md) · [Notebook](notebooks/20_causal_lm.ipynb)
- [x] c. Fine-tuning · [Note](notes/21_fine_tuning.md) · [Lecture](lectures/21_fine_tuning.md) · [Notebook](notebooks/21_fine_tuning.ipynb)
- [x] d. RLHF · [Note](notes/22_rlhf.md) · [Lecture](lectures/22_rlhf.md) · [Notebook](notebooks/22_rlhf.ipynb)
- [x] e. DPO · [Note](notes/23_dpo.md) · [Lecture](lectures/23_dpo.md) · [Notebook](notebooks/23_dpo.ipynb)
- [x] f. PPO for RLHF · [Note](notes/24_ppo_rlhf.md) · [Lecture](lectures/24_ppo_rlhf.md) · [Notebook](notebooks/24_ppo_rlhf.ipynb)
- [x] g. LoRA / QLoRA / Adapters · [Note](notes/25_lora.md) · [Lecture](lectures/25_lora.md) · [Notebook](notebooks/25_lora.ipynb)
- [x] h. Prompt Tuning · [Note](notes/26_prompt_tuning.md) · [Lecture](lectures/26_prompt_tuning.md) · [Notebook](notebooks/26_prompt_tuning.ipynb)
- [x] i. Prefix Tuning · [Note](notes/27_prefix_tuning.md) · [Lecture](lectures/27_prefix_tuning.md) · [Notebook](notebooks/27_prefix_tuning.ipynb)
- [x] j. In-Context Learning (Zero/Few-shot, CoT) · [Note](notes/28_in_context_learning.md) · [Lecture](lectures/28_in_context_learning.md) · [Notebook](notebooks/28_in_context_learning.ipynb)
- [x] k. Instruction Tuning · [Note](notes/29_instruction_tuning.md) · [Lecture](lectures/29_instruction_tuning.md) · [Notebook](notebooks/29_instruction_tuning.ipynb)
- [x] l. Constitutional AI (CAI) · [Note](notes/30_constitutional_ai.md) · [Lecture](lectures/30_constitutional_ai.md) · [Notebook](notebooks/30_constitutional_ai.ipynb)

### 4. Advanced components

- [x] a. RAG (naive, advanced, modular) · [Note](notes/31_rag.md) · [Lecture](lectures/31_rag.md) · [Notebook](notebooks/31_rag.ipynb)
- [x] b. Vector DBs (Faiss, Pinecone, Weaviate, Chroma, Qdrant, Milvus) · [Note](notes/32_vector_databases.md) · [Lecture](lectures/32_vector_databases.md) · [Notebook](notebooks/32_vector_databases.ipynb)
- [x] c. Hybrid Search (BM25 + DPR) · [Note](notes/33_hybrid_search.md) · [Lecture](lectures/33_hybrid_search.md) · [Notebook](notebooks/33_hybrid_search.ipynb)
- [x] d. Hallucination Detection & Mitigation · [Note](notes/34_hallucination.md) · [Lecture](lectures/34_hallucination.md) · [Notebook](notebooks/34_hallucination.ipynb)
- [x] e. Long Context Handling (sliding window, hierarchical, RoPE extension) · [Note](notes/35_long_context.md) · [Lecture](lectures/35_long_context.md) · [Notebook](notebooks/35_long_context.ipynb)
- [x] f. Quantization (GPTQ, AWQ, GGUF, 4-bit, 8-bit) · [Note](notes/36_quantization.md) · [Lecture](lectures/36_quantization.md) · [Notebook](notebooks/36_quantization.ipynb)
- [x] g. Speculative Decoding · [Note](notes/37_speculative_decoding.md) · [Lecture](lectures/37_speculative_decoding.md) · [Notebook](notebooks/37_speculative_decoding.ipynb)
- [x] h. Beam Search & Sampling (top-k, top-p, min-p, temperature) · [Note](notes/38_decoding.md) · [Lecture](lectures/38_decoding.md) · [Notebook](notebooks/38_decoding.ipynb)
- [x] i. LLM Agents & Tool Use · [Note](notes/39_agents.md) · [Lecture](lectures/39_agents.md) · [Notebook](notebooks/39_agents.ipynb)
- [x] j. Function / Tool Calling · [Note](notes/40_tool_calling.md) · [Lecture](lectures/40_tool_calling.md) · [Notebook](notebooks/40_tool_calling.ipynb)
- [x] k. Structured Outputs (JSON mode, grammar-constrained) · [Note](notes/41_structured_outputs.md) · [Lecture](lectures/41_structured_outputs.md) · [Notebook](notebooks/41_structured_outputs.ipynb)
- [x] l. Prompt Compression (LLMLingua, RECOMP) · [Note](notes/42_prompt_compression.md) · [Lecture](lectures/42_prompt_compression.md) · [Notebook](notebooks/42_prompt_compression.ipynb)
- [x] m. ReAct, MRKL, AutoGPT Loops · [Note](notes/43_agent_loops.md) · [Lecture](lectures/43_agent_loops.md) · [Notebook](notebooks/43_agent_loops.ipynb)
- [x] n. LLM-as-a-Judge · [Note](notes/44_llm_judge.md) · [Lecture](lectures/44_llm_judge.md) · [Notebook](notebooks/44_llm_judge.ipynb)

### 5. NLP applications

- [x] a. NMT · [Note](notes/45_translation.md) · [Lecture](lectures/45_translation.md) · [Notebook](notebooks/45_translation.ipynb)
- [x] b. Text Summarization · [Note](notes/46_summarization.md) · [Lecture](lectures/46_summarization.md) · [Notebook](notebooks/46_summarization.ipynb)
- [x] c. Sentiment Analysis · [Note](notes/47_sentiment.md) · [Lecture](lectures/47_sentiment.md) · [Notebook](notebooks/47_sentiment.ipynb)
- [x] d. QA · [Note](notes/48_question_answering.md) · [Lecture](lectures/48_question_answering.md) · [Notebook](notebooks/48_question_answering.ipynb)
- [x] e. Information Extraction (RE, EE, NER) · [Note](notes/49_information_extraction.md) · [Lecture](lectures/49_information_extraction.md) · [Notebook](notebooks/49_information_extraction.ipynb)
- [x] f. Conversational AI · [Note](notes/50_dialogue.md) · [Lecture](lectures/50_dialogue.md) · [Notebook](notebooks/50_dialogue.ipynb)
- [x] g. Text & Multi-Label Classification · [Note](notes/51_text_classification.md) · [Lecture](lectures/51_text_classification.md) · [Notebook](notebooks/51_text_classification.ipynb)
- [x] h. Text Generation · [Note](notes/52_text_generation.md) · [Lecture](lectures/52_text_generation.md) · [Notebook](notebooks/52_text_generation.ipynb)
- [x] i. Code Generation · [Note](notes/53_code_generation.md) · [Lecture](lectures/53_code_generation.md) · [Notebook](notebooks/53_code_generation.ipynb)
- [x] j. Semantic Search & Dense Retrieval · [Note](notes/54_dense_retrieval.md) · [Lecture](lectures/54_dense_retrieval.md) · [Notebook](notebooks/54_dense_retrieval.ipynb)
- [x] k. Document Understanding (DocVQA, LayoutLM) · [Note](notes/55_document_understanding.md) · [Lecture](lectures/55_document_understanding.md) · [Notebook](notebooks/55_document_understanding.ipynb)
- [x] l. ASR (Whisper, wav2vec 2.0) · [Note](notes/56_speech_recognition.md) · [Lecture](lectures/56_speech_recognition.md) · [Notebook](notebooks/56_speech_recognition.ipynb)
- [x] m. TTS (Tacotron, VITS, VALL-E) · [Note](notes/57_text_to_speech.md) · [Lecture](lectures/57_text_to_speech.md) · [Notebook](notebooks/57_text_to_speech.ipynb)
- [x] n. GEC · [Note](notes/58_grammar_correction.md) · [Lecture](lectures/58_grammar_correction.md) · [Notebook](notebooks/58_grammar_correction.ipynb)
- [x] o. Cross-lingual & Multilingual (mBERT, XLM-R, NLLB) · [Note](notes/59_multilingual.md) · [Lecture](lectures/59_multilingual.md) · [Notebook](notebooks/59_multilingual.ipynb)
