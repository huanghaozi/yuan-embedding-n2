"""Offline tokenizer for this model's single-sequence WordPiece configuration."""
import json, re, sys, unicodedata as ud
from pathlib import Path

class WordPiece:
    def __init__(self):
        spec=json.loads(Path(__file__).with_name('tokenizer.json').read_text(encoding='utf8'))
        self.vocab=spec['model']['vocab']
        self.special={x['content']:x['id'] for x in spec['added_tokens']}
        self.sep=re.compile('('+'|'.join(map(re.escape,self.special))+')')
        self.chinese=re.compile('[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff'
                                '\U00020000-\U0002a6df\U0002a700-\U0002b73f'
                                '\U0002b740-\U0002b81f\U0002b820-\U0002ceaf'
                                '\U0002f800-\U0002fa1f]')
    def words(self,string):
        pending=''
        for c in ud.normalize('NFD',string):
            cat=ud.category(c)
            if c in '\0\ufffd' or cat=='Mn' or (cat.startswith('C') and c not in '\n\r\t'):
                continue
            single=(cat.startswith('P') or (33<=ord(c)<=126 and not c.isalnum()) or self.chinese.match(c))
            if single or c.isspace():
                if pending:yield pending
                pending=''
                if single:yield c.lower()
            else:pending+=c.lower()
        if pending:yield pending

    def pieces(self,word):
        if len(word)>100:return [100]
        if word in self.vocab:return [self.vocab[word]]
        i=0
        codes=[]
        while i<len(word):
            for end in range(len(word),i,-1):
                key=('##' if i else '')+word[i:end]
                if key in self.vocab:
                    codes.append(self.vocab[key])
                    i=end
                    break
            else:return [100]
        return codes

    def tokenize(self,text,parse_special=True,limit=None):
        result=[]
        parts=self.sep.split(text.strip()) if parse_special else [text.strip()]
        for part in parts:
            if parse_special and part in self.special:
                if part=='[PAD]':raise ValueError('omit manual [PAD] tokens')
                result.append(self.special[part])
            else:
                for word in self.words(part):
                    result.extend(self.pieces(word))
                    if limit is not None and len(result)>=limit:break
            if limit is not None and len(result)>=limit:break
        return result[:limit]

    def encode(self,text):
        return [101]+self.tokenize(text,limit=510)+[102]

def convert(src,dst):
    tok=WordPiece()
    with open(src,encoding='utf-8-sig') as f,open(dst,'w',encoding='ascii') as g:
        for line in f:print(*tok.encode(line),file=g)

if __name__=='__main__':
    convert(sys.argv[1],sys.argv[2])
