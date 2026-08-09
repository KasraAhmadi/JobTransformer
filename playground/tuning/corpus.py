"""Fit resume/JD pairs for the segmentation sweep.

Twelve domains, deliberately spread across document SHAPES as well as subject
matter, because that is what segmentation is sensitive to:

  * ``bullet``  -- short dashed lines, little sentence punctuation. The case
                   where splitting on "." does almost nothing.
  * ``prose``   -- flowing paragraphs, few line breaks. The case where splitting
                   on newlines does almost nothing.
  * ``mixed``   -- prose summary over a bulleted body, the common real shape.

Every document is kept near 230-300 words so a pair fits inside the model's
1024-token budget with room to spare. That is deliberate: a truncated tail
produces unrankable spans, which would confound a study about where spans should
begin and end. ``sweep.py`` asserts the headroom rather than trusting it.

All pairs are genuine fits -- the resume matches the JD -- so the top-ranked span
has something real to find. Judging span quality on a mismatch would mostly
measure how the model represents absence.
"""

PAIRS = [
    {
        "id": "ml_engineer",
        "domain": "machine learning",
        "shape": "mixed",
        "resume": """Alex Morgan
Senior Machine Learning Engineer | NLP, Search, and Production ML

Summary
Machine learning engineer with 9 years of experience building, evaluating, and operating ranking and retrieval systems for consumer marketplaces at scale.

Core strengths
- Machine learning: transformer encoders, fine-tuning, embeddings, semantic similarity, learning to rank
- Engineering: Python, PyTorch, Hugging Face Transformers, FastAPI, Docker, Kubernetes, AWS
- Data: SQL, Spark, feature pipelines, offline and online evaluation harnesses

Experience
Staff Machine Learning Engineer, Northwind Commerce, 2021 to present
- Led the relevance team that rebuilt product search on a fine-tuned transformer bi-encoder, lifting add-to-cart rate 11 percent
- Owned training, evaluation, deployment, and on-call for four production models serving 40 million monthly users
- Built an offline evaluation harness with human-labeled relevance judgments that cut regression escapes to near zero
- Mentored five engineers and ran the design review process for the applied ML group

Machine Learning Engineer, Ravenline Systems, 2017 to 2021
- Shipped a recommendation service with embedding retrieval and a gradient boosted reranker
- Reduced p99 inference latency from 380 ms to 95 ms through batching, quantization, and caching
- Established model monitoring for drift, latency, and business metrics

Education
M.S. Computer Science, University of Washington, 2016""",
        "jd": """Senior Machine Learning Engineer - NLP Platform

About the role
We are building the search and recommendation platform behind our marketplace. You will own machine learning systems from problem definition through production operation, and set the technical direction for relevance.

Responsibilities
- Design, train, evaluate, and improve transformer encoders, retrieval models, and rerankers for search relevance
- Build robust Python services for batch and real-time inference, with clear interfaces, tests, and monitoring
- Develop data pipelines for training, feature generation, labeling, evaluation, and experimentation
- Establish offline and online evaluation for relevance, quality, latency, and business impact
- Deploy models with Docker and Kubernetes on AWS, and collaborate with platform engineering on capacity
- Mentor engineers, lead design reviews, and raise the quality bar for machine learning work

Required qualifications
- 5+ years of professional experience building machine learning systems in production
- Strong Python and PyTorch skills, including practical experience with neural network training
- Experience with transformers, tokenization, embeddings, ranking, and semantic search
- Experience taking models into production through APIs, batch jobs, monitoring, and incident response
- Working knowledge of Docker, Kubernetes, AWS, SQL, and data pipelines

Seniority and leadership
This is a senior individual contributor role. We expect independent ownership of ambiguous projects, thoughtful technical judgment, and mentorship of less experienced engineers.""",
    },
    {
        "id": "registered_nurse",
        "domain": "healthcare",
        "shape": "prose",
        "resume": """Priya Raman, RN, BSN
Critical Care Registered Nurse

Professional summary. Registered nurse with eight years of acute and critical care practice in high acuity hospital settings. Experienced in ventilator management, hemodynamic monitoring, titration of vasoactive drips, and rapid response participation. Known among colleagues for calm clinical judgment during codes and for teaching newly graduated nurses at the bedside.

Clinical experience. At Mercy General Hospital from 2019 to the present, I have worked as a charge nurse in a twenty four bed medical surgical intensive care unit. I manage assignments for a team of ten nurses across the shift, coordinate admissions and transfers with the house supervisor, and serve as the unit resource for sepsis bundle compliance. I led a unit practice council initiative that reduced central line associated bloodstream infections by forty percent over eighteen months through a standardized dressing change protocol and daily necessity review.

Earlier, at Saint Anne Regional from 2016 to 2019, I practiced in a mixed cardiac and surgical intensive care unit. I cared for post operative open heart patients, managed intra aortic balloon pumps and continuous renal replacement therapy, and precepted six new graduate nurses through their orientation period.

Licensure and certification. Registered Nurse license, state of Illinois, active and unencumbered. Critical Care Registered Nurse certification, CCRN, current. Advanced Cardiac Life Support and Basic Life Support instructor.

Education. Bachelor of Science in Nursing, University of Illinois at Chicago, 2016.""",
        "jd": """Critical Care Registered Nurse - Medical Surgical ICU

Position summary. Our medical surgical intensive care unit is seeking an experienced critical care registered nurse to join the night shift team. The successful candidate will deliver direct patient care to critically ill adults, function as a clinical resource for less experienced staff, and participate in unit quality improvement work.

Essential duties. The critical care nurse assesses, plans, implements, and evaluates nursing care for patients with complex and unstable conditions. This includes ventilator management and weaning, hemodynamic monitoring with arterial and central lines, titration of vasoactive and sedative infusions, and management of continuous renal replacement therapy. The nurse participates in rapid response and code events, communicates changes in patient condition to the intensivist team promptly, and documents accurately in the electronic health record.

The role carries charge nurse responsibility on a rotating basis, including assignment planning, throughput coordination with the house supervisor, and escalation of staffing or safety concerns. We expect active participation in sepsis bundle compliance, central line infection prevention, and other unit practice council initiatives.

Required qualifications. Current registered nurse licensure in the state, a Bachelor of Science in Nursing, and a minimum of three years of recent intensive care experience with adult patients. Critical Care Registered Nurse certification is strongly preferred. Advanced Cardiac Life Support and Basic Life Support certification are required at hire. Experience precepting new graduate nurses is valued.""",
    },
    {
        "id": "financial_accountant",
        "domain": "finance",
        "shape": "bullet",
        "resume": """Daniel Okafor, CPA
Senior Financial Accountant

- CPA licensed in New York since 2018, seven years of corporate accounting experience
- Owned the monthly close for a 900 million dollar revenue manufacturing segment
- Reduced close cycle from eleven business days to six through reconciliation automation
- Prepared consolidated financial statements under US GAAP for audit and SEC reporting
- Managed the external audit relationship with a Big Four firm across three annual cycles

Senior Financial Accountant, Kestrel Industrial Group, 2021 to present
- Lead the general ledger close, including accruals, prepaids, fixed assets, and intercompany eliminations
- Prepare balance sheet reconciliations and the supporting flux analysis for the controller
- Own revenue recognition under ASC 606 for multi element equipment and service contracts
- Coordinate the quarterly review and annual audit, delivering PBC schedules on an agreed timeline
- Documented and tested key SOX controls for the revenue and procure to pay cycles
- Implemented a NetSuite to Blackline reconciliation integration that eliminated 40 hours of manual work each month

Staff Accountant, Halden Foods, 2018 to 2021
- Performed bank, inventory, and accrued liability reconciliations for six legal entities
- Assisted with the transition to the new lease accounting standard ASC 842
- Built recurring journal entry templates and standardized the close checklist

Education and credentials
- Certified Public Accountant, New York
- B.S. Accounting, Rutgers University, 2017""",
        "jd": """Senior Financial Accountant

Reporting to the Assistant Controller, the Senior Financial Accountant owns significant portions of the monthly close and supports external reporting for a multi entity manufacturing organization.

Responsibilities
- Execute the monthly and quarterly general ledger close, including journal entries, accruals, prepaid amortization, and fixed asset activity
- Perform and review balance sheet account reconciliations, investigating and resolving aged reconciling items
- Prepare intercompany eliminations and support consolidation of domestic and foreign subsidiaries
- Apply US GAAP revenue recognition guidance under ASC 606 to equipment, installation, and service arrangements
- Produce flux analysis and variance commentary for the controller and the FP&A team
- Serve as a primary contact for the external auditors, preparing requested schedules and supporting documentation
- Document, test, and remediate internal controls in scope for SOX compliance
- Identify and implement automation opportunities within the close and reconciliation process

Required qualifications
- Bachelor's degree in Accounting
- Active CPA license
- Five or more years of progressive accounting experience, including public accounting or a large corporate environment
- Strong working knowledge of US GAAP, including ASC 606 and ASC 842
- Hands on experience with a major ERP such as NetSuite, SAP, or Oracle, and with a reconciliation tool such as Blackline
- Demonstrated experience supporting external audits and SOX control testing""",
    },
    {
        "id": "marketing_manager",
        "domain": "marketing",
        "shape": "prose",
        "resume": """Sofia Almeida
Growth Marketing Manager

Summary. Growth marketer with seven years of experience owning demand generation for business to business software companies. I plan and run integrated campaigns across paid search, paid social, email, and webinars, and I am comfortable owning a pipeline number rather than an impressions number.

Growth Marketing Manager, Lumen Analytics, 2022 to present. I own a two point four million dollar annual paid media budget across Google Ads, LinkedIn, and programmatic display. Working closely with sales development, I rebuilt the lead scoring model in Marketo and HubSpot, which raised marketing qualified lead to sales qualified lead conversion from nine percent to seventeen percent in three quarters. I run a quarterly campaign calendar that ties content, events, and nurture streams to a single pipeline target, and I report attributed pipeline weekly to the revenue leadership team. Last year my programs sourced eleven million dollars in pipeline against an eight million dollar goal.

Demand Generation Specialist, Vireo Software, 2019 to 2022. I managed search and social campaigns, built and tested landing pages, and ran a webinar program that grew from two hundred to two thousand registrants per quarter. I introduced systematic A/B testing on email subject lines and landing page copy, and I maintained the campaign reporting dashboards in Salesforce and Looker.

Skills. Paid search and paid social, marketing automation with Marketo and HubSpot, Salesforce reporting, SQL for campaign analysis, content strategy, budget management, and cross functional work with sales.

Education. B.A. Communications, Boston University, 2018.""",
        "jd": """Growth Marketing Manager - Demand Generation

We are hiring a Growth Marketing Manager to own demand generation for our business to business software products. This person is accountable for sourced pipeline, not for activity metrics, and will work in close partnership with the sales development and revenue operations teams.

What you will do. You will own the paid media budget across search, social, and display, allocating spend across channels based on measured pipeline contribution rather than on cost per lead alone. You will design and execute integrated campaigns that combine content, email nurture, webinars, and field events against a quarterly pipeline target. You will partner with revenue operations to maintain lead scoring and routing in the marketing automation platform, and you will be responsible for the accuracy of campaign attribution reporting in Salesforce.

You will run a disciplined testing program across creative, audience, landing page, and offer, and you will report results and recommendations to revenue leadership on a weekly cadence. You will also work with product marketing to ensure campaign messaging reflects current positioning.

What we are looking for. Five or more years of demand generation experience in business to business software, with direct ownership of a paid media budget of at least one million dollars annually. Deep hands on experience with a marketing automation platform such as Marketo or HubSpot and with Salesforce reporting. Comfort with data, including writing basic SQL for campaign analysis. A track record of hitting or exceeding a sourced pipeline goal.""",
    },
    {
        "id": "mechanical_engineer",
        "domain": "manufacturing",
        "shape": "bullet",
        "resume": """Thomas Berger, P.E.
Senior Mechanical Design Engineer

Professional profile
- Ten years designing precision mechanical assemblies for industrial and medical equipment
- Licensed Professional Engineer, mechanical, state of Michigan
- Expert in SolidWorks, GD&T per ASME Y14.5, tolerance stack analysis, and design for manufacturability

Senior Mechanical Design Engineer, Arcline Medical Devices, 2020 to present
- Lead mechanical designer for a benchtop diagnostic analyzer now in its third production generation
- Own the full mechanical release package: 3D models, detailed drawings, GD&T, bills of material, and ECOs
- Perform tolerance stack up analysis and FEA for structural and thermal loads using SolidWorks Simulation
- Drive design for manufacturability reviews with injection molding, sheet metal, and machining suppliers
- Reduced housing assembly part count from thirty one to eighteen, cutting unit cost by twenty two percent
- Support design verification testing, including vibration, drop, and thermal cycling to IEC 60601 requirements
- Maintain design history file documentation to satisfy FDA design control requirements under 21 CFR 820.30

Mechanical Engineer, Halcyon Automation, 2015 to 2020
- Designed conveyor, fixture, and end of arm tooling for automated assembly cells
- Selected motors, bearings, linear guides, and pneumatics from vendor catalogs against calculated duty cycles
- Created and maintained drawing standards and a reusable component library for the design group

Education
- B.S. Mechanical Engineering, Michigan State University, 2015""",
        "jd": """Senior Mechanical Design Engineer - Medical Instrumentation

Our instrumentation group designs benchtop diagnostic equipment for clinical laboratories. We are looking for a senior mechanical design engineer to own the mechanical design of major subsystems from concept through production release and sustaining engineering.

Key responsibilities
- Create and own 3D models, detailed manufacturing drawings, and complete release packages in SolidWorks
- Apply geometric dimensioning and tolerancing per ASME Y14.5 and perform tolerance stack up analysis on critical interfaces
- Conduct structural and thermal finite element analysis to support design decisions
- Lead design for manufacturability and design for assembly reviews with injection molding, sheet metal, and precision machining suppliers
- Drive part count and cost reduction across mechanical assemblies without compromising performance
- Support design verification and validation testing, including vibration, mechanical shock, and thermal cycling
- Maintain design history file documentation consistent with FDA design control requirements
- Manage engineering change orders and bill of material accuracy through the product lifecycle

Qualifications
- Bachelor's degree in Mechanical Engineering; Professional Engineer license is a plus
- Seven or more years of mechanical design experience with released production hardware
- Expert level SolidWorks skill, including surfacing, large assembly management, and drawing creation
- Demonstrated command of GD&T and tolerance analysis
- Experience in a regulated environment, preferably medical devices under 21 CFR 820 or ISO 13485
- Direct experience working with contract manufacturers and component suppliers""",
    },
    {
        "id": "high_school_teacher",
        "domain": "education",
        "shape": "prose",
        "resume": """Marcus Whitfield
High School Mathematics Teacher

Summary. Certified secondary mathematics teacher with six years of classroom experience across algebra, geometry, and advanced placement calculus. I hold a state professional teaching certificate in mathematics for grades seven through twelve. My practice centers on formative assessment and on making student thinking visible, and I have consistently raised outcomes for students who arrived below grade level.

Teaching experience. At Riverside High School from 2021 to the present I teach five sections daily, including two sections of advanced placement calculus AB and three sections of algebra two. My advanced placement pass rate has risen from fifty four percent to seventy eight percent over three years. I redesigned the algebra two curriculum map around spaced retrieval practice and common formative assessments, working with the two other algebra teachers to align pacing and share item analysis. I serve as the mathematics department lead for data review, facilitating our professional learning community meetings every other week.

At Eastgate Academy from 2019 to 2021 I taught geometry and integrated mathematics, sponsored the math team, and ran an after school tutoring program that served roughly forty students each semester. I also mentored a first year teacher through the district induction program.

Certification and education. Professional Educator License, mathematics, grades seven through twelve, current through 2028. Master of Education in Curriculum and Instruction, Ohio State University, 2021. Bachelor of Science in Mathematics, Miami University, 2019.""",
        "jd": """High School Mathematics Teacher

Riverbend Unified School District seeks a certified high school mathematics teacher for the coming academic year. The successful candidate will teach a mixed schedule that may include algebra, geometry, and advanced placement calculus, and will contribute to the mathematics department's collaborative planning work.

Responsibilities. The teacher plans and delivers standards aligned mathematics instruction to secondary students of varied readiness levels, using formative assessment to adjust instruction and to identify students who need additional support. The teacher designs and administers common assessments in collaboration with grade level colleagues, participates in item analysis and data review during professional learning community meetings, and maintains accurate grade and attendance records.

The teacher is expected to differentiate instruction for students working below grade level as well as for students in advanced coursework, to communicate proactively with families about student progress, and to participate in department curriculum mapping and pacing work. Sponsorship of a club, team, or after school tutoring program is encouraged and compensated through the extracurricular stipend schedule.

Qualifications. Candidates must hold a valid state teaching certificate endorsed in mathematics for grades seven through twelve, or be eligible for reciprocity. A bachelor's degree in mathematics or a closely related field is required and a master's degree in education or mathematics is preferred. We are especially interested in candidates with experience teaching advanced placement calculus and with a demonstrated record of improving outcomes for students entering below grade level.""",
    },
    {
        "id": "enterprise_sales",
        "domain": "sales",
        "shape": "mixed",
        "resume": """Rachel Nguyen
Enterprise Account Executive

Summary
Enterprise software seller with eight years closing six and seven figure agreements with Fortune 500 accounts. Consistent quota attainment, strong command of MEDDIC, and a track record of multi threaded deals across procurement, security, and executive sponsors.

Enterprise Account Executive, Cobalt Data Systems, 2021 to present
- Carry a two point eight million dollar annual quota for net new logos in financial services
- Attained 118, 104, and 131 percent of quota in the last three fiscal years
- Closed the largest new logo in company history, a four point one million dollar three year agreement with a global bank
- Average deal cycle of nine months across an average of seven stakeholders per opportunity
- Run structured discovery and mutual action plans using the MEDDIC qualification framework
- Partner with solution engineering, security review teams, and legal to move enterprise procurement forward

Account Executive, Northbay Software, 2018 to 2021
- Sold into mid market manufacturing and logistics accounts, average contract value 140 thousand dollars
- Built territory from an unworked patch to one point three million dollars in annual recurring revenue
- Consistently maintained pipeline coverage above three and a half times quota

Skills
Enterprise sales cycles, MEDDIC, executive engagement, mutual action plans, Salesforce hygiene, forecast accuracy, contract negotiation, and partnering with channel and solution engineering teams.

Education
B.A. Economics, University of Michigan, 2017""",
        "jd": """Enterprise Account Executive - Financial Services

We are hiring an Enterprise Account Executive to sell our data platform into large financial services institutions. This is a net new logo role carrying an annual quota in the mid seven figures, with an assigned named account list of roughly thirty target institutions.

What the role involves
- Own the full sales cycle from prospecting through close for complex, multi stakeholder enterprise agreements
- Build and execute account plans for named financial services institutions, identifying and developing executive sponsorship
- Run rigorous discovery and qualification using a structured methodology such as MEDDIC or Command of the Message
- Navigate enterprise procurement, information security review, and legal negotiation to contract signature
- Coordinate solution engineers, professional services, and partner resources throughout the deal
- Maintain accurate pipeline and forecast in Salesforce, with disciplined stage hygiene and close date integrity
- Deliver against a quarterly and annual quota with pipeline coverage of at least three times

What you bring
- Six or more years of enterprise software sales experience with a record of quota attainment
- Demonstrated experience closing agreements of one million dollars or more in annual contract value
- Direct experience selling into banking, insurance, or capital markets institutions
- Fluency with a formal qualification framework and with multi threaded, long cycle deals
- Excellent written and verbal communication with technical and executive audiences""",
    },
    {
        "id": "ux_designer",
        "domain": "design",
        "shape": "bullet",
        "resume": """Iris Kowalski
Senior Product Designer

Profile
- Nine years of product design experience across consumer and enterprise software
- End to end practice: discovery research, interaction design, visual design, and design system stewardship
- Fluent in Figma, prototyping, accessibility standards, and quantitative design evaluation

Senior Product Designer, Wavelength Health, 2021 to present
- Own design for the patient scheduling and intake experience used by 2 million patients annually
- Led a discovery research program of thirty two moderated interviews and a diary study that reframed the intake roadmap
- Redesigned the appointment booking flow, reducing completion time from six minutes to two minutes forty seconds
- Raised booking completion rate by nineteen percent, measured through a staged rollout and holdout comparison
- Maintain and extend the design system in Figma, including component API, tokens, and contribution guidelines
- Drive WCAG 2.1 AA conformance across the surface, working with engineering on keyboard and screen reader support
- Partner daily with product management and engineering from problem framing through implementation review

Product Designer, Junction Labs, 2016 to 2021
- Designed onboarding, settings, and billing experiences for a business to business analytics product
- Ran usability testing sessions and synthesized findings into prioritized design recommendations
- Built and maintained the first shared component library for the product organization

Education
- B.F.A. Graphic Design, Rhode Island School of Design, 2016""",
        "jd": """Senior Product Designer - Patient Experience

Our patient experience team designs the digital surfaces patients use to find care, book appointments, and complete intake. We are looking for a senior product designer to own a core surface end to end.

In this role you will
- Own design for a major product surface from problem framing through launch and iteration
- Plan and conduct generative and evaluative research, including moderated interviews, usability testing, and diary studies
- Translate research insight into interaction models, information architecture, and detailed interface design
- Produce high fidelity design and prototypes in Figma, at a level of specification engineering can build from
- Define success metrics with product management and evaluate launched work against them
- Contribute components, patterns, and documentation to the shared design system
- Ensure designs meet WCAG 2.1 AA accessibility conformance, partnering with engineering on assistive technology support
- Present work and rationale to cross functional partners and to design leadership in critique

What we are looking for
- Six or more years of product design experience with shipped, measurable outcomes
- A portfolio demonstrating end to end ownership, not only visual execution
- Strong research skills and comfort planning your own studies
- Expert Figma skill including component and design system work
- Demonstrated attention to accessibility
- Experience in healthcare, or another regulated and high stakes domain, is a plus""",
    },
    {
        "id": "supply_chain_analyst",
        "domain": "logistics",
        "shape": "mixed",
        "resume": """Omar Haddad
Supply Chain Analyst

Summary
Supply chain analyst with six years in demand planning and inventory optimization for consumer goods distribution. Strong SQL and Python, deep experience with SAP and with statistical forecasting.

Senior Supply Chain Analyst, Crestwood Distribution, 2021 to present
- Own demand forecasting for a 4,200 SKU portfolio across eight distribution centers
- Improved forecast accuracy, measured as weighted MAPE, from thirty four percent to twenty one percent
- Rebuilt safety stock policy using service level targets and demand variability by SKU class, releasing 6.8 million dollars in working capital while holding fill rate above 97 percent
- Run the monthly sales and operations planning cycle, reconciling commercial forecast with supply constraints
- Build and maintain SQL and Python pipelines feeding Power BI dashboards used by operations leadership
- Lead root cause analysis on stockouts and expedite events, presenting findings to the director of operations

Supply Chain Analyst, Bellhaven Foods, 2019 to 2021
- Produced replenishment plans and purchase order recommendations in SAP ECC
- Tracked supplier on time in full performance and ran quarterly business reviews with key vendors
- Automated a manual weekly inventory reporting process, saving twelve hours per week

Skills
SQL, Python with pandas, SAP ECC and IBP, Power BI, Excel modeling, statistical forecasting, inventory policy, sales and operations planning

Education
B.S. Industrial Engineering, Purdue University, 2019""",
        "jd": """Supply Chain Analyst - Demand Planning and Inventory

The supply chain analytics team supports demand planning, inventory policy, and network performance for our distribution business. We are hiring an analyst to own forecasting and inventory optimization for a significant portion of the portfolio.

Responsibilities
- Own statistical demand forecasting for an assigned product portfolio, including model selection, parameter tuning, and override governance
- Measure and improve forecast accuracy using weighted MAPE and bias, and report performance monthly
- Set and maintain inventory policy, including safety stock and reorder points, balancing service level targets against working capital
- Participate in the monthly sales and operations planning process, reconciling commercial demand signals with supply and capacity constraints
- Build and maintain data pipelines and dashboards that make inventory and service performance visible to operations leadership
- Investigate stockouts, expedites, and excess inventory, and present root cause findings with recommended actions
- Partner with procurement, transportation, and warehouse operations on cross functional improvement projects

Requirements
- Bachelor's degree in industrial engineering, supply chain, operations research, statistics, or a related quantitative field
- Four or more years of experience in demand planning, inventory management, or supply chain analytics
- Strong SQL skills and working proficiency in Python or R for analysis
- Hands on experience with an ERP such as SAP, and with a business intelligence tool such as Power BI or Tableau
- Practical understanding of statistical forecasting methods and inventory theory
- Demonstrated ability to present analysis and recommendations to operations leadership""",
    },
    {
        "id": "cybersecurity_analyst",
        "domain": "security",
        "shape": "bullet",
        "resume": """Nadia Petrov
Senior Security Operations Analyst

Profile
- Seven years in security operations, incident response, and detection engineering
- GIAC Certified Incident Handler and CompTIA Security+ certified
- Deep hands on experience with Splunk, CrowdStrike, and the MITRE ATT&CK framework

Senior Security Operations Analyst, Halberd Financial, 2021 to present
- Serve as tier three escalation and incident commander for the twenty four by seven security operations center
- Led incident response for eleven confirmed intrusions, including a business email compromise contained within four hours
- Built and tuned 140 detection rules in Splunk Enterprise Security mapped to MITRE ATT&CK techniques
- Cut mean time to detect from fourteen hours to under two hours through detection engineering and log source onboarding
- Reduced false positive alert volume by sixty percent, recovering roughly twenty analyst hours per week
- Run purple team exercises with the offensive security group and convert findings into new detections
- Own the incident response runbook library and lead post incident reviews with engineering and legal

Security Analyst, Corvid Systems, 2018 to 2021
- Triaged endpoint and network alerts from CrowdStrike Falcon and Palo Alto firewalls
- Performed host and memory forensics on compromised endpoints and produced written incident reports
- Onboarded cloud audit log sources from AWS CloudTrail and Microsoft 365 into the SIEM

Education and certification
- GIAC Certified Incident Handler, GCIH
- B.S. Information Systems, Georgia Institute of Technology, 2018""",
        "jd": """Senior Security Operations Analyst - Detection and Response

Our security operations center defends a regulated financial services environment. We are hiring a senior analyst to act as an escalation point for complex investigations and to strengthen our detection coverage.

Core responsibilities
- Act as tier three escalation for security alerts, leading complex investigations to a documented conclusion
- Serve as incident commander during declared security incidents, coordinating containment, eradication, and recovery
- Design, build, tune, and maintain detection rules in the SIEM, mapped to MITRE ATT&CK techniques
- Reduce mean time to detect and mean time to respond through detection engineering and log source coverage
- Systematically reduce false positive volume so analyst attention goes to real signal
- Perform endpoint, memory, and cloud forensics as required by an investigation
- Onboard and validate new log sources, including cloud audit logs and SaaS telemetry
- Participate in purple team exercises and translate findings into durable detection content
- Author and maintain incident response runbooks, and facilitate blameless post incident reviews

Required experience
- Five or more years in security operations, incident response, or detection engineering
- Strong hands on experience with a SIEM platform, Splunk preferred, including writing and tuning detections
- Working knowledge of an EDR platform such as CrowdStrike, SentinelOne, or Microsoft Defender
- Practical command of the MITRE ATT&CK framework applied to detection coverage
- Experience leading incident response in a regulated environment
- Relevant certification such as GCIH, GCIA, GCFA, or OSCP is preferred""",
    },
    {
        "id": "clinical_research",
        "domain": "pharmaceutical",
        "shape": "prose",
        "resume": """Elena Vasquez
Senior Clinical Research Associate

Summary. Senior clinical research associate with seven years of monitoring experience across phase two and phase three oncology and cardiovascular trials. I have monitored more than one hundred and forty site visits, and I am experienced in risk based monitoring, source data verification, and site relationship management under ICH GCP.

Experience. At Meridian Clinical Research from 2021 to the present I serve as lead clinical research associate on a phase three oncology program spanning twenty two sites across North America. I conduct site qualification, initiation, routine monitoring, and close out visits, and I write and resolve monitoring visit reports within the sponsor's five day timeline. I mentor three junior associates, performing co monitoring visits and reviewing their reports before submission. I identified a systematic informed consent documentation deficiency at four sites and drove the corrective and preventive action plan that closed all findings before the sponsor audit.

At Ardent Trials from 2018 to 2021 I monitored phase two cardiovascular studies, managing a caseload of eight to ten active sites. I performed source data verification against electronic case report forms in Medidata Rave, tracked and reconciled serious adverse event reporting, and supported the clinical trial application submissions for two protocols.

Credentials. Certified Clinical Research Associate through the Association of Clinical Research Professionals. Thorough working knowledge of ICH GCP E6 R2, FDA 21 CFR Parts 50, 54, 56, and 312.

Education. B.S. Biology, University of California San Diego, 2017.""",
        "jd": """Senior Clinical Research Associate - Oncology

Our clinical operations group is seeking a senior clinical research associate to monitor sites on late phase oncology programs. This is a regionally based role with expected travel of approximately sixty percent.

Role description. The senior clinical research associate is responsible for the conduct of site qualification, initiation, interim monitoring, and close out visits according to the monitoring plan and to ICH GCP. The associate verifies that the trial is conducted in accordance with the approved protocol, that informed consent has been properly obtained and documented, and that investigational product accountability is complete and accurate. Source data verification and source data review are performed at the level defined by the risk based monitoring strategy.

The associate authors monitoring visit reports and follow up letters within contractual timelines, escalates significant findings to the clinical trial manager promptly, and drives issues to documented resolution including corrective and preventive action where warranted. The senior associate is additionally expected to mentor junior monitors, conduct co monitoring visits, and review reports for quality before submission.

Qualifications. A bachelor's degree in a life science discipline and a minimum of four years of independent on site monitoring experience are required, with oncology therapeutic experience strongly preferred. Candidates must have a thorough working knowledge of ICH GCP and applicable FDA regulations, experience with an electronic data capture system such as Medidata Rave, and a demonstrated record of high quality monitoring visit reports delivered on time.""",
    },
    {
        "id": "civil_engineer",
        "domain": "construction",
        "shape": "mixed",
        "resume": """James Ellsworth, P.E., S.E.
Senior Structural Engineer

Summary
Licensed structural engineer with eleven years designing commercial and institutional buildings in high seismic regions. Professional Engineer and Structural Engineer licensed in California.

Senior Structural Engineer, Fulcrum Structural Group, 2019 to present
- Engineer of record for fourteen projects totaling 1.9 million square feet, including a six story hospital wing and two mid rise concrete residential towers
- Perform lateral system design for seismic and wind loading under ASCE 7 and the California Building Code
- Design reinforced concrete, structural steel, and post tensioned systems using ETABS, SAP2000, and RAM
- Lead constructability coordination with architects, mechanical engineers, and contractors through design development
- Review shop drawings, respond to requests for information, and perform structural observation during construction
- Mentor four junior engineers and review their calculation packages before issue

Structural Engineer, Kestrel Engineering, 2014 to 2019
- Produced calculations and construction documents for tilt up warehouses, schools, and retail structures
- Performed seismic evaluation and retrofit design for existing unreinforced masonry and non ductile concrete buildings
- Supported peer review responses on two projects subject to alternative means design review

Licensure and education
- Professional Engineer, civil, California; Structural Engineer, California
- M.S. Structural Engineering, University of California Berkeley, 2014
- B.S. Civil Engineering, Cal Poly San Luis Obispo, 2013""",
        "jd": """Senior Structural Engineer - Commercial and Institutional Buildings

Our structural practice designs commercial, healthcare, and institutional buildings throughout the western United States. We are seeking a senior structural engineer to take project engineer of record responsibility and to mentor developing staff.

Primary duties
- Serve as engineer of record on commercial and institutional building projects from schematic design through construction administration
- Perform gravity and lateral system design in reinforced concrete, structural steel, masonry, and wood
- Execute seismic and wind design in accordance with ASCE 7 and the applicable state building code
- Develop analytical models and perform analysis using ETABS, SAP2000, RAM, or equivalent software
- Produce and check calculation packages, construction documents, and specifications
- Coordinate with architects, mechanical and electrical engineers, and contractors throughout design development
- Review shop drawings and submittals, respond to requests for information, and conduct structural observation site visits
- Provide technical mentorship and calculation review for junior engineering staff

Required qualifications
- Bachelor's degree in Civil Engineering; master's degree in structural engineering preferred
- Professional Engineer license required; Structural Engineer license strongly preferred
- Eight or more years of building structural design experience
- Demonstrated experience with seismic design in a high seismic region
- Proficiency with commercial structural analysis software and with construction document production
- Experience with healthcare or other agency reviewed projects is an advantage""",
    },
]


def word_count(text: str) -> int:
    return len(text.split())


if __name__ == "__main__":
    print(f"{len(PAIRS)} pairs")
    print(f"{'id':24s}{'domain':16s}{'shape':8s}{'resume w':>10s}{'jd w':>8s}")
    for pair in PAIRS:
        print(f"{pair['id']:24s}{pair['domain']:16s}{pair['shape']:8s}"
              f"{word_count(pair['resume']):>10d}{word_count(pair['jd']):>8d}")
