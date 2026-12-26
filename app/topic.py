"""Is this post about Indonesian politics? The models were trained on political posts only, so a score
for anything else would be meaningless. The check looks for political terms and returns the ones it
found, so the app can show why a post was accepted. scripts/check_topic.py measures it on the dataset.
"""
import re

# Terms that make a post political on their own, wherever they appear.
STRONG = r'''
pemilu pilpres pilkada pileg pilgub pilbup pilwalkot capres cawapres caleg cagub cawagub cabup cawali paslon kampanye
kpu bawaslu tps quick\s*count hitung\s+cepat surat\s+suara pemilih dapil parpol partai koalisi oposisi
dpr dprd dpd mpr legislat\w+ parlemen fraksi panja ruu revisi\s+uu undang-undang perppu perpres keppres
presiden wapres menteri menko mensesneg menkeu mendagri menlu menhan menag menkes mentan menaker mendikbud\w* mendikdasmen
wamen\w* kemen\w+ kabinet reshuffle istana gubernur wagub bupati wabup wali\s*kota walkot
kudeta makar pemberontakan separatis\w* pemekaran
politik politis\w* politikus kpk mahkamah\s+konstitusi mk\s+ri makzul\w* pemakzulan ijazah
pdip pdi-p pdi\s+perjuangan golkar gerindra nasdem pkb pks demokrat ppp psi hanura perindo
prabowo gibran jokowi joko\s+widodo megawati anies ganjar mahfud puan bahlil purbaya ahok luhut sby susilo\s+bambang airlangga
muhaimin cak\s+imin kaesang dedi\s+mulyadi kdm pramono\s+anung bobby\s+nasution sri\s+mulyani budi\s+arie zulhas zulkifli\s+hasan
hasto rocky\s+gerung fadli\s+zon teddy\s+indra ridwan\s+kamil listyo\s+sigit tito\s+karnavian raja\s+juli natalius\s+pigai erick\s+thohir
pemerintah koruptor kapolri wakapolri bansos blt bsu ketum caketum ormas jokowisme soeharto habibie gus\s+dur sandiaga tom\s+lembong pigai
mbg makan\s+bergizi\s+gratis kopdes koperasi\s+(?:desa\s+)?merah\s+putih danantara ikn ibu\s+kota\s+nusantara apbn apbd
'''
# Terms that also appear in crime, sport or world news. Two different ones are needed.
WEAK = r'''
pemerintahan negara kebijakan pejabat rakyat korupsi tersangka polri tni panglima kejagung kejaksaan jaksa
demo demonstrasi unjuk\s+rasa mahasiswa hakim pajak subsidi anggaran bbm pertalite pertamina bumn bpjs asn pns guru
rezim kekuasaan jabatan dilantik pelantikan mundur rapat senayan pemprov pemkab pemkot kades desa wna tka sertifikat utang
nkri konstitusi pidana sidang vonis reformasi demokrasi aset sawit tambang nikel impor
'''


def _pattern(words):
    return re.compile(r'(?<![\w])(?:' + '|'.join(sorted(words.split(), key=len, reverse=True)) + r')(?![\w])', re.I)


STRONG_RE, WEAK_RE = _pattern(STRONG), _pattern(WEAK)
# Titles that contain a strong term without being about politics.
NOT_POLITICS = re.compile(r'presiden\s+(?:fifa|uefa|klub|direktur|komisaris|real\s+madrid|barcelona)|partai\s+(?:final|semifinal|puncak|laga)', re.I)


def political_terms(headline, body='', ocr=''):
    """Return (is_political, terms). The headline and image text count fully. A body needs two strong terms,
    because long articles often name an official in passing."""
    def find(pattern, text):
        seen = {}
        for m in pattern.finditer(NOT_POLITICS.sub(' ', text)):
            seen.setdefault(' '.join(m.group().lower().split()), None)
        return list(seen)
    front = headline + ' . ' + ocr
    strong, weak, inside = find(STRONG_RE, front), find(WEAK_RE, front), find(STRONG_RE, body)
    terms = list(dict.fromkeys(strong + weak + inside))
    return bool(strong) or len(weak) >= 2 or len(inside) >= 2, terms
