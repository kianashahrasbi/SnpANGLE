from urllib.error import HTTPError
import time
from Bio import Entrez
import nltk
import re
import datetime
st=time.time()
import spacy
import en_core_web_sm
nlp = en_core_web_sm.load()
curatedPapers=[]
import nltk
from nltk.tokenize.punkt import PunktSentenceTokenizer
tokenizer = PunktSentenceTokenizer()
from word2number import w2n

# ---------------------------------------------------------------------------
# FIX 1: load a full trained spaCy pipeline instead of a blank one.
# "English()" like "spacy.blank("en")") only builds the tokenizer. It has
# no tagger, no dependency parser and no named-entity recognizer attached.

# FIX 2: compare the string label NORP (nationality / religious / political group).
# ---------------------------------------------------------------------------

all_abs = []

def getNationality(abstract):
    places=[]
    for ent in abstract.ents:
        
        if (ent.label_ == 'NORP'):
            if ((str(ent) not in places) and len(str(ent)) > 3 ):
                places.append(str(ent))

    return ' '.join(places)

def getcohortSizes(abstract):
    cohort = ['', '']
    numModifiers = []
    ControlKeywords = 'individuals control controls normal healthy'.split()
    Patientkeywords = 'individuals patients patient case cases women men subjects participants'.split()
    for tok in abstract:
        if (tok.dep_ == 'nummod'):
            try:
                numModifiers.append([tok.orth_, tok.head.text + tok.nbor(1).text + tok.nbor(2).text])
            except:
                pass

    # Only take the first match per keyword set, since the primary/first-reported
    # cohort is labeled in ground truth (replication/secondary cohorts in the abstract must not overwrite it).
    for temp in numModifiers:
        temp[1] = temp[1].replace('-', '')
        if not cohort[1] and any(word in temp[1] for word in ControlKeywords):
            try:
                cohort[1] = _to_number(temp[0])
            except:
                pass
        elif not cohort[0] and any(word in temp[1] for word in Patientkeywords):
            try:
                cohort[0] = _to_number(temp[0])
            except:
                pass

    return cohort


def _to_number(token_text):
    cleaned = token_text.replace(',', '').strip()
    if not cleaned:
        return None
    if cleaned.isdigit():
        return int(cleaned)
    try:
        return int(w2n.word_to_num(cleaned))   
    except ValueError:
        return None                            



def preprocess_for_rulebased(text):
    return text.replace('(', '').replace(')', '').replace(' n ', 'with n').replace('p.', 'p')


def parse_pvalue(pvalue_str):
    if not pvalue_str:
        return None
    cleaned = pvalue_str.replace('·', '.').strip()
    try:
        return float(cleaned)
    except ValueError:
        return None


def is_significant(pvalue_str, threshold=0.05):
    value = parse_pvalue(pvalue_str)
    return value is not None and value < threshold


def getPvaluess(abstractText, p_threshold=0.05):
    sent_tokenize_list = tokenizer.tokenize(abstractText)
    PSNPList = []
    sentences=[]

    for sentence in sent_tokenize_list:
        sentences.append(sentence)
        senten=sentence
        sentence = ''.join(c for c in sentence if c not in '(){} []')
        sentence = sentence.replace('odds ratio of','OR=').replace('odds ratio','OR').replace('-value', '').replace('value ', '').replace('meta','').replace('combined','').replace('combine','').replace('add','').replace('p of','p =')
        sentence = sentence.replace('⁻', '-').replace('¹', '1').replace('²', '2').replace('³', '3').replace('⁴', '4').replace('⁵', '5').replace('⁶', '6').replace('⁷', '7').replace('⁸', '8').replace('⁹', '9')
        OR = re.finditer("OR[\s]?[=><≥≤]?[ \s]?[-+]?\d[\.·]?\d*[\s]*", sentence)
        if re.findall("[pP][\s]?[=><≥≤][ \s]?[-+]?\d[\.·]?\d*[\s]?[x×]?[\s]?[0-9eE]?[0-9]?[\s]?[+-⁻]?[\s]?..", sentence,flags=re.IGNORECASE):#resultsSentence

            # print(sentence)
            sentence = re.sub('(?=)(\s)(?=[\d+=><≥≤×*x(10)-])', '', sentence)
            sentence = re.sub('([×*xX]10)', 'E', sentence)
            sentence = sentence.replace('=10', '=1e').replace('>10','>1e' ).replace('<10','<1e' ).replace('≥10','≥1e').replace('≤10','≤1e')
            sentence = re.sub('(\s?[×*xX]\s?E)', 'E', sentence)
            #print(sentence)
            SNPList   = []
            PvalList = []
            ORList=[]
            

            P = re.finditer("[pP][\s]?[=><≥≤][ \s]?[-+]?(\d[\.·]?\d*)?[\s]?[x×]?[\s]?([eE][⁻+-]\d*)?[¹²³⁴⁵⁶⁹]*", sentence)

            for m in P:
                temp=''.join(c for c in m.group(0) if c not in 'pP><≤≥= ')
                PvalList.append([ temp,m.start()])

            
            for m in OR:
                temp = ''.join(c for c in m.group(0) if c not in 'OR><≤≥= ')
                ORList.append([temp, m.start()])
           
            S = re.finditer("(rs\d[-]*[\w]*)",sentence)

            for m in S:
                SNPList.append([m.group(), m.start()])

            
            if (len(PvalList) > len(SNPList) and SNPList ):
                if (len(SNPList)==1 ):
                    for temp in range (1,len(PvalList)):
                        SNPList.append(SNPList[0])


                else:
                    while (PvalList and (SNPList[0][1]-PvalList[0][1] >0)):
                        PvalList.pop(0)

            elif (len (PvalList) ==1 and len(SNPList)>1):
                for temp in range(1, len(SNPList)):
                    PvalList.append(PvalList[0])

            if (len(ORList) > len(SNPList) and SNPList):
                while (ORList and (SNPList[0][1] - ORList[0][1] > 0)):
                    ORList.pop(0)

            for i in SNPList:
                x=['-1','']
                y=['-1','']

                if PvalList:
                    x=PvalList.pop(0)
                if ORList:
                    y=ORList.pop(0)

                # Only keep results with a significant p-value.
                if x[0] == '-1' or not is_significant(x[0], p_threshold):
                    continue

                if (y[0]!='-1'):
                    PSNPList.append([i[0], x[0],y[0], senten])
                else:
                    PSNPList.append([i[0], x[0], '', senten])

    return PSNPList



def getPubMedId(targetD,year1,year2,nPub):
    
    targetD ="(("+"\""+year1+"\"[Date - Publication] : "+"\""+year2+"\"[Date - Publication]))"+"AND "+"\"" + targetD + "\" " +"AND(\"Polymorphism, Single Nucleotide\"[Mesh Terms] OR \"Genetic Predisposition to Disease\"[Mesh Terms] OR \"Genome-Wide Association Study\"[Mesh Terms])"
    Entrez.email = "k.shahrasbi@liacs.leidenuniv.nl" 
  
    
    ############## CHANGED #################
    handle = Entrez.esearch(db="pubmed", term=targetD, RetMax=1)
    Rlist = Entrez.read(handle)
    total_count = int(Rlist["Count"])

    # Fetch all IDs
    handle = Entrez.esearch(db="pubmed", term=targetD, RetMax=total_count)
    Rlist = Entrez.read(handle)
    IDlist = Rlist["IdList"]
    return IDlist

def getPubMedArticle(IDs):
    
    AllRecords = []
    
    IDlists=[IDs[i:i + 200] for i in range(0, len(IDs), 200)]
    for IDlist in IDlists:
        attempt=1
        while attempt <= 3:
            try:
                fetch_handle = Entrez.efetch(db="pubmed", id=IDlist, rettype="null", retmode="xml", parsed=True)
                if 'fetch_handle' in locals():
                    data = Entrez.read(fetch_handle)
                    fetch_handle.close()
                    for i in data['PubmedArticle']:
                        AllRecords.append([i])
                    #print(i)
                attempt = 4
            except HTTPError as err:
                if 500 <= err.code <= 599:
                    print("Received error from server %s" % err)
                    print("Attempt %i of 3" % attempt)
                    attempt += 1
                    time.sleep(15)
                else:
                    raise
  
    return AllRecords


def extractInfo(PaperRecords):
    
    j=0
    numberOfAbsWithSNP = 0
    numberOfAbs = len(PaperRecords)
    for record in PaperRecords:
        # getabstract
        try:  # check for abstract
            abstract = record[0]['MedlineCitation']['Article']['Abstract']['AbstractText']
        except KeyError:
            continue
        abstractText = ""
        for k in abstract:
            abstractText += (str(k))
        
            
        
        
        sent = nltk.tokenize.wordpunct_tokenize(abstractText)
        SNPstr = ([w for w in set(sent) if w.startswith('rs')] or [w for w in set(sent) if w.startswith('ss')])
        if SNPstr:
            numberOfAbsWithSNP+=1
            # spaCy
            abstractText = preprocess_for_rulebased(abstractText)
            abstractTextt = nlp(abstractText)
            #print(record[0]['MedlineCitation']['PMID'])
            all_abs.append(abstractText)
            
            pValuesExtracted = getPvaluess(abstractText)
            if(pValuesExtracted):
                #print(pValuesExtracted)
                population = getNationality(abstractTextt)
                gSize = getcohortSizes(abstractTextt)
            # gSize=getGroupSize(abstractText)
                patientSize = gSize[0]
                controlSize = gSize[1]
                #print(patientSize, controlSize)
                writeInfo(j, record, abstractText, population, patientSize, controlSize, SNPstr, pValuesExtracted)
                j += 1

    return numberOfAbs, numberOfAbsWithSNP


def writeInfo(j,record,abstractText,population,patientSize,controlSize,SNPstr, pValuesExtracted):
    curatedPapers.append([])
    curatedPapers[j].append(str(record[0]['MedlineCitation']['PMID']))# ID
    curatedPapers[j].append(str(record[0]['MedlineCitation']['Article']['ArticleTitle']))  # title
    curatedPapers[j].append(record[0]['MedlineCitation']['Article']['ArticleDate']) # date
    curatedPapers[j].append(str(abstractText))  # abstract
    curatedPapers[j].append(population)  # population
    curatedPapers[j].append(patientSize)  # Patient Group Size
    curatedPapers[j].append(controlSize)  # Control Group Size
    curatedPapers[j].append(str(SNPstr))  # SNP list found
    curatedPapers[j].append(pValuesExtracted) #extracted P values
    curatedPapers[j].append(0)  #extracted frequency

    if curatedPapers[j][2]:
        
        x = curatedPapers[j][2][0].get('Day').zfill(2) + curatedPapers[j][2][0].get('Month').zfill(2) + curatedPapers[j][2][0].get('Year')
        try:
            curatedPapers[j][2] = datetime.datetime.strptime(x, "%d%b%Y").date()
        except:
            try:
                curatedPapers[j][2] = datetime.datetime.strptime(x, "%d%m%Y").date()
            except:
                print(curatedPapers[j][2],"ERROR")

    else:
        curatedPapers[j][2] =''


def extract_rulebased(file_number, abstract_id, text):

    rb_text = preprocess_for_rulebased(text)
    doc = nlp(rb_text)

    pvalues_extracted = getPvaluess(rb_text)
    if not pvalues_extracted:
        return []

    ethnicity = getNationality(doc)
    patient_size, control_size = getcohortSizes(doc)

    rows = []
    for snp_id, pvalue, orvalue, sentence in pvalues_extracted:
        rows.append({
            "SNPID": snp_id, "Pvalue": pvalue, "ORvalue": orvalue,
            "EvidenceSentence": sentence, "Ethnicity": ethnicity,
            "PatientSize": patient_size, "ControlSize": control_size,
        })
    return rows


def curate(disease,year1,year2,nPub):
    
    curatedPapers.clear()
    if '-' in disease:
        disease=disease +" OR "+ disease.replace("-", "")
    
    ############## CHANGED #################
    IDlist=getPubMedId(disease,year1,year2,nPub=None)
    
    PaperRecords=getPubMedArticle(IDlist)
    
    

    nAbs,nSP=extractInfo(PaperRecords)
    
    print(nAbs, nSP)
    
    with open("abstracts_list.txt", "w", encoding="utf-8") as f:
        for ab in all_abs:
            f.write(ab.replace("\n", " ") + "\n\n")
    return(curatedPapers,nAbs,nSP)




  

