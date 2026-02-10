import stanza
from nltk.tokenize import TweetTokenizer


sentence = "https://t.co/p4fczNupk4"



print(sentence.isascii())

'''
tk = TweetTokenizer()
geek = tk.tokenize(a)
  
print(geek)
'''
'''
stanza.download('en') # download English model
nlp = stanza.Pipeline('en', tokenize_pretokenized=True) # initialize English neural pipeline
documents = [
    "#criminals👇👇👇🚨🚨🚨 https://t.co/p4fczNupk4",
    "https://t.co/em7EehrOlO #VoterFraud",
    "Amen https://t.co/WukmuhS0bD"
]
in_docs = [stanza.Document([], text=d) for d in documents]
doc = nlp(in_docs) # run annotation over a sentence
print(doc)
'''