from naive_bayes import train_nb, predict, docs

def test_spam_and_ham():
    vocab, counts, priors = train_nb(docs)
    assert predict("free money", vocab, counts, priors) == 1
    assert predict("noon meeting", vocab, counts, priors) == 0