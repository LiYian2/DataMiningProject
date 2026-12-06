"""Only the frozen normal-record confirmation pair; train4 stays unopened."""
from download_normal import main

if __name__ == '__main__':
    main(['hai-23.05/hai-train3.csv', 'haiend-23.05/end-train3.csv'],
         manifest_name='context_train3_download.json')
