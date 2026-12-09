from cascade.normalize import payee


def test_feed_noise_is_dropped():
    assert payee("POS PURCHASE GREENROOTS NURSERY #4821") == "GREENROOTS NURSERY"
    assert payee("VISA DEBIT GREENROOTS NURSERY ****1180") == "GREENROOTS NURSERY"
    assert payee("greenroots nursery preauth") == "GREENROOTS NURSERY"


def test_words_that_carry_meaning_stay():
    assert payee("TAP *MAPLE HARDWARE") == "TAP MAPLE HARDWARE"
    assert payee("E-TFR FROM L CHEN") == "E-TFR FROM L CHEN"
    assert payee("CHQ 512") == "CHQ"
