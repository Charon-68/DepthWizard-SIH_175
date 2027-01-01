#!/bin/bash
# Photos of Hong Kong (DOP5000, 0.2 m) for the tiles named: bash get_hongkong_photos.sh T11-NE-C T11-SW-B
# The server does not send one certificate of its chain. It is fetched here and checked against the roots this computer trusts.
set -e
cd "$(dirname "$0")"
ROOTS=/etc/pki/tls/certs/ca-bundle.crt
curl -sSfL -o link.crt https://www1.eCert.gov.hk/root/ecert_ssl_ca_3-17.crt
openssl x509 -inform der -in link.crt > link.pem 2>/dev/null || openssl x509 -in link.crt > link.pem
openssl verify -CAfile $ROOTS link.pem
cat $ROOTS link.pem > chain.pem
for tile in "$@"; do
    mkdir -p $tile
    curl -sSfL --cacert chain.pem --retry 5 -o $tile/photo.zip \
        "https://open.hkmapservice.gov.hk/OpenData/directDownload?productName=DOP5000&sheetName=$tile&&productFormat=TIFF"
    python3 -c "import sys, zipfile; z = zipfile.ZipFile('$tile/photo.zip'); print('$tile', z.testzip() or 'whole', [(i.filename, i.file_size) for i in z.infolist()])"
done
echo PHOTOS FINISHED
