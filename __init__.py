import sys, os
#sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from flask import Flask, redirect, url_for, request, session, render_template
import sys
#for deployment on server
#sys.path.insert(0,"/var/www/snpcurator/snpcurator/")
#from autoCurator import curate, nlp
from rulebased_pipeline import curate, nlp

import time
app = Flask(__name__)


@app.route('/')
def index():
    return render_template('home.html')

@app.route('/home', methods=['POST', 'GET'])
def set_session():
    session.clear()
    if request.method == 'POST':
        user = request.form['nm']
        session['name'] = request.form['nm']
        session['name'] = session.get('name')
        session['year1'] = request.form['year1']
        session['year1'] = session.get('year1')

        session['year2'] = request.form['year2']
        session['year2'] = session.get('year2')

        session['NumOfPub'] = None 
    
        return redirect(url_for('results'))
    return render_template("home.html")


@app.route('/resultss', methods=['POST', 'GET'])
def resultss():
    
    session['name'] = request.args.get('name', None)
    session['year1'] = request.args.get('year1', None)
    session['year2'] = request.args.get('year2', None)
    session['NumOfPub'] = request.args.get('NumOfPub', None)
    
    name = session.get('name')
    year1 = session.get('year1')
    year2 = session.get('year2')
    NumOfPub = session.get('NumOfPub')

    cPapers, nAbs, nSP = curate(name, year1, year2, NumOfPub)
    results_dict, paper_count, snp_count = formulateSNP(cPapers)


    print("Abstracts:", nAbs, "with SNPs:", nSP)
    print("Results:", snp_count, "SNPs from", paper_count, "papers")


    return render_template("results.html",
                           disease=name,
                           rows=results_dict,
                           SNPCount=snp_count,
                           PaperCount=paper_count,
                           AbsrtactCount=nAbs,
                           AbsrtactSNPCount=nSP)



@app.route('/results', methods=['POST', 'GET'])
def results():
    
    name = session.get('name')
    year1 = session.get('year1')
    year2 = session.get('year2')
    NumOfPub = session.get('NumOfPub')


    cPapers, nAbs, nSP = curate(name, year1, year2, NumOfPub)
    results_dict, paper_count, snp_count = formulateSNP(cPapers)

    
    return render_template("results.html",
                           disease=name,
                           rows=results_dict,
                           SNPCount=snp_count,
                           PaperCount=paper_count,
                           AbsrtactCount=nAbs,
                           AbsrtactSNPCount=nSP)



@app.route('/About')
def GoToAbout():
    return render_template('about.html')



def formulateSNP(d):
    data = []
    countPapers = 0
    for i in d:
        if i[8]:
            countPapers = countPapers + 1
        for n in (n for n in i[8] if (n[1] != '' or n[2] != '')):
            
            try:
                x = float(n[1])
                n[1] = x
            except:
                pass
            try:
                x = int(i[5])
                i[5] = x
            except:
                pass
            try:
                x = int(i[6])
                i[6] = x
            except:
                pass
            finally:
                data.append([i[0], i[1], i[2], n[0], n[1], n[2], n[3], i[4], i[5], i[6],i[9]])
    AllSnp=[]
    for i in data:
        AllSnp.append(i[3])
        

    for i in data:
        
        i[10]=AllSnp.count(i[3])

    keys = ["PMID", "Title", "Date", "SNP", "Pvalue", "ORvalue", "EvidenceSent", "Ethnicity", "PatientSize","ControlSize","Frequency"]
    countSNP = len(data)

    Results = dict(zip(keys, zip(*data)))
    
    R = [Results, countPapers, countSNP]
    return R



@app.errorhandler(500)
def internal_server_error(error):
    app.logger.error('Server Error: %s', (error))
    return render_template('500.htm'), 500


app.secret_key = 'tsdhisiusdfdsfaSecsdfsdfrfghdetkey'
if __name__ == "__main__":
    st = time.time()
    app.run(threaded=True, debug=True)
    '''with open('myfile.txt', 'a') as f:
        f.write("Run time in main: " + str(time.time()  - st))'''
