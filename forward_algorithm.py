import nltk
from collections import defaultdict

nltk.download('punkt')
nltk.download('averaged_perceptron_tagger_eng')

corpus = """
Artificial intelligence is transforming the modern world by enabling machines to perform tasks 
that were once considered uniquely human. Researchers and developers are constantly building 
new systems that can learn from data and improve over time. Many industries are adopting these 
technologies to enhance productivity and efficiency. For example, healthcare organizations use 
AI to analyze medical records and assist doctors in diagnosing diseases quickly. Similarly, 
financial institutions rely on machine learning models to detect fraudulent transactions and 
manage risks effectively.

Education is another field that benefits from intelligent systems. Students can access personalized 
learning experiences through adaptive platforms that adjust content based on their progress. 
Teachers also use data-driven tools to monitor performance and provide targeted support. In 
transportation, autonomous vehicles are being developed to reduce accidents and improve traffic 
management. These vehicles use sensors and algorithms to understand their surroundings and make 
decisions in real time.

Despite these advancements, there are concerns about the ethical implications of artificial 
intelligence. Issues such as data privacy, job displacement, and algorithmic bias must be carefully 
addressed. Governments and organizations are working together to create regulations that ensure 
responsible use of technology. By balancing innovation with ethical considerations, society can 
fully benefit from the potential of artificial intelligence.
"""

words = nltk.word_tokenize(corpus)
tagged = nltk.pos_tag(words)

def simplify(tag):
    if tag.startswith("NN"):
        return "Noun"
    elif tag.startswith("VB"):
        return "Verb"
    elif tag == "IN":
        return "Preposition"
    elif tag.startswith("RB"):
        return "Adverb"
    else:
        return None

training_data = []
sentence = []

for word, tag in tagged:
    s = simplify(tag)
    if s:
        sentence.append((word, s))
    if word == ".":
        if sentence:
            training_data.append(sentence)
        sentence = []

start_counts = defaultdict(int)
transition_counts = defaultdict(lambda: defaultdict(int))
emission_counts = defaultdict(lambda: defaultdict(int))
state_counts = defaultdict(int)

for sent in training_data:

    start_counts[sent[0][1]] += 1

    for i, (word, state) in enumerate(sent):

        state_counts[state] += 1
        emission_counts[state][word] += 1

        if i > 0:
            prev = sent[i-1][1]
            transition_counts[prev][state] += 1

states = list(state_counts.keys())

V = len(set(words))  

total_sentences = len(training_data)
start_prob = {
    s: (start_counts[s] + 1) / (total_sentences + len(states))
    for s in states
}

transition_prob = {}
for prev in states:
    transition_prob[prev] = {}
    total = sum(transition_counts[prev].values())
    for curr in states:
        count = transition_counts[prev][curr]
        transition_prob[prev][curr] = (count + 1) / (total + len(states))

emission_prob = {}
for state in states:
    emission_prob[state] = {}
    total = state_counts[state]

    for word in set(words):
        count = emission_counts[state][word]
        emission_prob[state][word] = (count + 1) / (total + V)

def forward_algorithm(sentence):

    obs = sentence.split()
    T = len(obs)

    alpha = [{} for _ in range(T)]

    # Initialization
    for s in states:
        alpha[0][s] = start_prob[s] * emission_prob[s].get(obs[0], 1/V)

    # Recursion
    for t in range(1, T):
        for curr in states:
            total = 0
            for prev in states:
                total += alpha[t-1][prev] * transition_prob[prev][curr]

            alpha[t][curr] = total * emission_prob[curr].get(obs[t], 1/V)

    final_prob = sum(alpha[T-1][s] for s in states)

    return alpha, final_prob

test_sentence = "machines learn from data"

alpha, prob = forward_algorithm(test_sentence)


normalized_prob = prob ** (1/len(test_sentence.split()))

print("States:", states)

print("\nForward Table:")
for t in range(len(alpha)):
    print(f"Time {t}:", alpha[t])

print("\nFinal Probability:", prob)

print("\nNormalized Probability :", normalized_prob)
